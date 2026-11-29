# ATTACK 2: Step 0 (TRSE) repair, sync build (gap 8, fix pass 1, landing script)

Team Alpha attack agent, 2026-11-28. Worktree `/mnt/scratch/tfm_worktrees/sub/20261128-132703-s6f_step0attack2` at
`5c0e8d2`. I wrote none of this code. I am the second attacker. **Nothing committed or pushed. No pipeline, WATCHER or
real Step 0/Step 1 run on the main tree. No relay. No GPU (`CUDA_VISIBLE_DEVICES=""` on every python command), no
rigs, no ssh.** The main tree was read only. I copied four of its files into `data/attack2/`: `trse_context.json`,
`daily3.json`, `daily3_current.json` and the version file. No draw values were printed. The repro datasets are
synthetic, apart from the one dry run on the copied real files. That run printed only regime fields and the cut-off
date, and the report does not repeat the date.

## Prior record

### Searches run

1. Reused, not redone: the Prior record sections of `READY_STEP0_SYNC_20261128.md` (searches 1-3),
   `READY_STEP0_FIX1_20261128.md`, `READY_STEP0_TESTS_20261128.md`, the first attack
   (`/home/michael/tfm_worktrees/sub/20261128-120355-s6c_step0attack/docs/drafts/step0_repair_v1/ATTACK_STEP0_REPAIR_20261128.md`)
   and the design (`/home/michael/tfm_worktrees/_review/step0_design_v1.md:7-70`).
2. Added for this pass: `/bin/grep -rIlE 'TOCTOU|read twice|running_in_tree|EXDEV|cross-device|KeyboardInterrupt'`
   over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_*
   docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/`, the main tree's
   `docs/exchange/`, `docs/drafts/step0_repair_v1/` and the first attack report.
   - Hits: `docs/CHAPTER_1_WINDOW_OPTIMIZER.md:332` (read: a miner `offset` read twice; not this subject), and
     `READY_STEP0_FIX1_20261128.md:98` (read: the description of `running_in_tree`; it does not say the check
     misses processes whose working directory is outside the tree).
3. Read: main `logs/e2e_session/OWNER_RULING_step0_build_20261128.txt` items 1-5, and the runbook.

### Documents that decide or record this subject

| Doc | Where | What |
|---|---|---|
| owner ruling (main) `OWNER_RULING_step0_build_20261128.txt` | items 1-5 | F2-A + F3-A, cap 50, four-field refresh, Beta after the build |
| design `step0_design_v1.md` | `:283-286` | loader: if no dataset is frozen in the process, "behave as today and print that identity was not checked" |
| `READY_STEP0_FIX1_20261128.md` | B1-B5, n1 | the fixes attacked here |
| `READY_STEP0_SYNC_20261128.md` | sections 3-4, 7 | gap 8, the new tests, open points |
| first attack (s6c) | N1, N3, N4, N5 | recorded notes |

### Labels

| Item | Label |
|---|---|
| K1 Step 0 reads the dataset twice (context built on A, stamped B) | NEW |
| K2 Ctrl-C / SIGTERM after the carry leaves history + lock; rerun blocked | NEW |
| K3 `--evidence-dir` on another filesystem: crash at the move, history + lock left | NEW |
| K4 busy-process check misses a process whose working directory is outside the tree | NEW (the check is ALREADY RECORDED, FIX1 `:98`; the gap is not) |
| K5 test gaps: 8 surviving mutants, including Step 0's "context NOT overwritten" on a failed carry | NEW |
| N-a the stop path removes the lock file (lost-update mechanism shown) | NEW (note) |
| `--force-step 0` does not force Step 0 | ALREADY RECORDED (first attack N5) |
| fork children import from the main tree | ALREADY RECORDED (first attack N1) |
| loader accepts any context when no dataset is frozen | ALREADY RECORDED (design `:285-286`) |
| Anything that changes a ruling | none |

### Not searched

The host outside `/home/michael/tfm_worktrees`, `/mnt/scratch` and the main tree; ser8 archives; the private
repository; project files not in the repository (including `claude/TFM_LEARNING_LOOP_OWNER_INTENT_20261124.md`);
chat with the owner.

## Set-up

- Copied byte for byte from s6e (`git -C $S status --porcelain`, without `data/`): the 10 code/test files and
  `docs/drafts/step0_repair_v1/*`. sha256 of all 10 files: `data/attack2/copyin_sha256.txt` (`db314802…`).
- **All 10 match the landing list** in `READY_STEP0_SYNC_20261128.md` section 6 (for example `trse_context_io.py`
  `7106febf…`, `scripts/step0_landing_refresh.py` `564778bc…`, `tests/test_step0_trse_repair.py` `da2a5fb9…`).
- Mutants ran in a clone outside the repo, `/mnt/scratch/tfm_worktrees/sub/s6f_scratch/clone` (`git clone --shared`
  at `5c0e8d2`, plus the 10 files). After the run, all 10 files there pass `sha256sum -c` again. That clone can be
  deleted.

## Breaks

### K1. Step 0 reads the dataset twice. A context built on file A can carry file B's identity and is then accepted

**Where.** `trse_step0.py:856` reads the draws (`load_draws`). `:857` then reads the same path again to make the
identity (`dataset_identity`). If the file is replaced between the two reads, the context's numbers come from A,
while `context_identity` names B. `context_matches` (`trse_context_io.py:161-189`) then accepts it for B, because
the sha256 and the count are B's.

**Repro.** `data/attack2/repro/r_step0_toctou.pyt` (synthetic A = 1200 records, B = 1300). It wraps `load_draws` so a
publish (`os.replace`) lands after the first read. Output (`r_step0_toctou.out`, `e6d2446d…`):
```
context n_draws (draws it was built on): 1200
context_identity record_count: 1300 | identity sha256 == B's: True
context_matches(ctx, identity of B): (True, 'MATCH')
```

**Limits.** Under WATCHER the dataset param is rewritten to the frozen, immutable version path
(`agents/watcher_agent.py:2160-2166`), so this cannot happen there. The landing script also passes the version
path (`scripts/step0_landing_refresh.py:191`). It can happen only on a direct Step 0 run on the mutable
`daily3.json` alias, during a publish, in a window of a few milliseconds. [How often a publish could overlap a direct
run: UNVERIFIED.]

**Effect on hit rate.** In that window, Step 1 would set Rule A bounds from regime fields of draws it is not
searching. Prediction: none measurable at that rate. The measurement that would settle it: none needed. The fix is
cheap:
- read the bytes once, then hash and parse those same bytes; or
- check `n_draws == context_identity.dataset.record_count` before saving.

### K2. Ctrl-C or SIGTERM after the carry leaves the history and lock in the tree. The rerun is blocked

**Where.** `scripts/step0_landing_refresh.py:296-301` catches only `Stop` and `Exception`. `KeyboardInterrupt` and
the default SIGTERM skip the clean-up at `:304-317`. The history file the carry made (`:237`) and the lock stay in
the tree. There is no `RESULT` line and no `EVIDENCE.sha256`. Then the precondition at `:143` stops every rerun.

**Repro.** `r_landing_interrupt.pyt` on a copy tree with the real copied files (`repro/mktree.sh`). It raises
`KeyboardInterrupt` right after the real carry. Output (`r_landing_interrupt.out`, `e0c4ada3…`):
```
RUN1 raised KeyboardInterrupt: simulated Ctrl-C after the carry
AFTER RUN1: history file left in tree: True | lock left: True | live unchanged: True | RESULT line in log: False | EVIDENCE.sha256 written: False
STOP check failed: no history file yet (trse_context_confirmed_windows.json); ...
RUN2 (plain rerun) exit 1
```

**Limits.** The live context is unchanged and still holds the 20 entries, so nothing is lost. But the tree is
changed (history + lock), and the owner has to move the file by hand before the refresh can run. Fix: use
`except BaseException` for the clean-up (or `try/finally`), and add a SIGTERM handler that raises.

### K3. An evidence folder on another filesystem crashes the stop path after the carry

**Where.** `scripts/step0_landing_refresh.py:310` uses `os.replace(hist, ev/...)`, which raises `EXDEV` across
filesystems. This line is outside the `try`, so the script ends with a traceback. The history file and the lock stay
in the tree, the "byte-identical" line is never written, and the rerun is blocked (as in K2).

**Repro.** A copy tree with one non-object entry added to the copied live context (a "carry made but wrong" stop),
run with `--evidence-dir /dev/shm/...`. Output (`r_xdev.out`, `f355372a…`): the entry-equality `STOP`, then
`OSError: [Errno 18] Invalid cross-device link`, and `trse_context_confirmed_windows.json` plus `.lock` left in the
tree.

**Limits.** The runbook uses the default evidence folder under the root, on the same filesystem, so the runbook path
is not hit. Fix: `shutil.move`, or refuse an evidence folder on another device.

### K4. The busy-process check only sees processes whose working directory is in the tree

**Where.** `running_in_tree` (`scripts/step0_landing_refresh.py:92-110`) matches on the working directory only.
WATCHER never changes directory (no `chdir` in `agents/watcher_agent.py`). So `nohup python3
~/distributed_prng_analysis/agents/watcher_agent.py ...` started from `~` is not seen, even though its command line
names the tree.

**Repro.** A fake process with argv `fake <tree>/trse_step0.py` and working directory `/`:
- the refresh passed the check and swapped (`r_busy_outside_cwd.out`, `b715b0f5…`, exit 0);
- control: the same process with its working directory in the tree was caught (`r_busy_inside_cwd.out`,
  `d5ab8f07…`, exit 1).

**Limits.** This is a precondition, not the swap guard. The live sha256 re-checks (`:217`, `:256`) still catch a
change to the live context. They do not catch a Step 1 process writing the history file, which then fails the count
check at `:242` (a stop, exit 1). Fix: also match when the command line contains `root`.

### K5. The tests do not bind on 8 of 13 mutants I tried

Runner: `repro/mutants.sh` (`cc240e09…`). Results: `repro/mutants_attack2.txt` (`8ba44ae2…`). Each mutant was
applied in the clone, only the named gates were run, and the file was restored (the sha256 check passed after the
run).

| Mutant | Gates run | Result |
|---|---|---|
| M1 `running_in_tree` returns `[]` | L1 | **SURVIVED** |
| M2 no "live unchanged just before the swap" check (`:256`) | L1 | **SURVIVED** |
| M3 no candidate sha256 = pointer check (`:209`) | L1 | **SURVIVED** |
| M4 no candidate cut-off = pointer check (`:213`) | L1 | **SURVIVED** |
| M5 `write_json_atomic` is a plain `open(path,"w")` | F1-lock | **SURVIVED** |
| M6 `LOCK_SH` instead of `LOCK_EX` | F1-lock | caught |
| M7 **Step 0 swallows a failed carry and overwrites the context** (`trse_step0.py:896` `return 1` removed) | G6, G8 | **SURVIVED** |
| M8 no record_count compare | G5-unit, G8-gap8 | caught |
| M9 no after-check "Step 1 loader accepts it" (`:290`) | L1 | **SURVIVED** |
| M10 lock file not removed on a stop (`:313`) | L1 | **SURVIVED** |
| M11 WATCHER freshness ignores params | G5, F1-params | caught |
| M12 write-back `context_accepted` always True | G4 | caught |
| M13 Step 0's own freshness ignores params | G5-script | caught |

The most important gap is **M7**. The F3 promise "if the carry fails, the old context is not overwritten"
(`trse_step0.py:883-896`) has no test in `trse_step0.py`. L1 tests only the landing script's own failed carry. If a
later edit dropped that `return 1`, the history would be lost silently. A test would make the history path a
directory, run the real `trse_step0.py --force`, and assert exit 1 and a byte-identical context. M1-M4 and M9 are
guards that a good run never exercises, so L1 cannot see them. M5 (atomicity) is hard to test, and I rate it low.

## Notes (not breaks)

- **N-a. The stop path removes the lock file.** `scripts/step0_landing_refresh.py:312-313` does it, though
  `trse_context_io.py:327-328` says never to. The mechanism is shown in `r_lock_edges.out` (`eb92fb2e…`): writer A
  holds the lock, reads the history and sleeps; the lock file is unlinked; writer B locks a new file and writes; A
  then writes. Result: `entries ['holder'] (LOST UPDATE)`. In the landing script this needs a writer running during
  a stop, which the precondition is meant to exclude (but see K4). Fix: leave the lock file (it is gitignored).
- **Nested lock.** Taking `_history_lock` twice in one process blocks for good (a child was still blocked after
  3 s). No production path nests it today: the only callers are `trse_context_io.py:447`, `:482`, `trse_step0.py:888`,
  `window_optimizer.py:1252-1255` (carry, then append, one after the other) and the landing script `:237`.
- **Read-only directory.** `append_history_entry` raises `PermissionError` (atomic write needs the directory).
  - Step 1 treats it as non-fatal (`window_optimizer.py:1259-1260`).
  - Step 0 fails closed: exit 1, context kept.
- **n1 type strictness.** Caller params that arrive as `numpy.int64` or `5.0` make WATCHER's check STALE every
  run. Step 0's own check uses the argparse `int` (`trse_step0.py:814-815`), so Step 0 then exits "fresh" and writes
  nothing. That wastes one cheap child launch; nothing is wrong.
- **Manifest path.** WATCHER's freshness reads `REPO_ROOT/agent_manifests` (`agents/watcher_agent.py:1026`). The
  run reads `self.config.manifests_dir`, default relative `agent_manifests` (`:374`, `:2080`). These are the same
  unless WATCHER runs from another directory or with another config.

## Held (what I ran)

- **(a) gap 8.**
  - `context_matches` always needs an equal sha256 (`trse_context_io.py:175`) and an equal count (`:177`). Alias
    paths, symlinks and `path` are never compared. So no context of other bytes can match through a frozen check
    (K1 is the one way in, upstream of the stamp).
  - The re-read cut-off is used only if the bytes hash to `frozen.sha256` (`:114`).
  - Under WATCHER's real pointer freeze, a matching context is not refused: on the copied live files, the
    manifest's `first_draw`/`last_draw` equal the version file's first and last `{date, session}` (checked by
    program; values not printed).
  - `record_count` −1 (`verify_record_count=False`, `miner/dataset_authority.py:548`) would fail closed. No
    production caller passes it (grep).
- **(b) B1-B5, n1.**
  - Dedup is stable: canonical JSON with `sort_keys`. A NaN entry carries once and then 0 more, and the landing
    equality still holds (`r_lock_edges.out`).
  - The live legacy list has 20 entries in timestamp order, with no shared timestamps and no canonical duplicates.
  - `legacy_carried_keys` grows only with new legacy contents (bounded at 20 on the live data).
  - The lock file and temp files are gitignored (`.gitignore:48`, `:82`; `git check-ignore -v`).
  - B5 under `LOCK_SH` is caught (M6).
- **(c) landing script.**
  - **Dry run on a copy of the live files: exit 0.** All four fields match (`short_persistence`, `0.8275`, `True`,
    `18068`); kept 20, trimmed 0; the loader accepts; Rule A is ACTIVE (`data/attack2/ev1.out`, `2228a8fd…`; real
    time 4.3 s).
  - The swap is a temp file plus `os.replace`, and the temp file is removed on any `BaseException` (`:269-272`).
  - I found no path that replaces the live file when a check fails. No half-written live file is possible. The 20
    entries are always in either the live file or the history (K2 and K3 leave them in both).
- **(d) Rule A.** I extracted the blocks myself against `git show 5c0e8d2:`:
  - bayesian `:645-693` → `:637-685`, sha256 `0d2850b4060d` on both sides, identical;
  - partition `:3015-3035` → `:3017-3037`, `ca54bafcf749` on both sides, identical.
  - I read the loader against both BASE loaders (`git show 5c0e8d2:window_optimizer_bayesian.py:36-58`, the old
    partition hunk). The order, the messages, the version guard and the error paths are the same. The only addition
    is the "identity not checked" line.
- **(e) WATCHER.**
  - Freshness for Step 0 is by identity (`agents/watcher_agent.py:2042-2045`), and the freeze-failure behaviour is
    unchanged (`get_step_io_from_manifest` already resolved the pointer at BASE, `:962`).
  - `skip_on_fail` is still `true` (`agent_manifests/trse.json:12`).
  - `--force-step 0` skips only WATCHER's check (first attack N5, ALREADY RECORDED).
- **Suite.** `tests/test_step0_trse_repair.py`, this tree, `TMPDIR` under `data/attack2/`: 29/30 PASS. The one red is
  HYGIENE, because my own repro files under `data/attack2/repro/` appeared during the run (ignored files in `git
  status --ignored`; "main: False" = main tree unchanged). Log: `data/attack2/suite_baseline.log` (`dccc9…`, 5 min
  37 s). Not rerun clean.

## Files

`data/attack2/` (gitignored, not for landing):
- `copyin_sha256.txt`, `suite_baseline.log`, `ev1.out`, `ev1/`;
- `repro/`: `mktree.sh`, `*.pyt` (Python run as text files), `mutants.sh`, `mutants_attack2.txt`, `r_*.out`, and
  the `ev_*` evidence folders;
- `base_*.py.txt` (BASE copies used for the Rule A check).

`find data -name '*.py'` is empty, and `data/` has no symlinks. The copy trees were deleted.
