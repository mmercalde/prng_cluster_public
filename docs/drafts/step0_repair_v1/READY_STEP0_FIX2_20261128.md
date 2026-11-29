# READY: Step 0 (TRSE) repair, fix pass 2 (attack 2 K1-K5, N-a)

Team Alpha build agent, 2026-11-28. Worktree `/mnt/scratch/tfm_worktrees/sub/20261128-134933-s6g_step0fix2`, on
`5c0e8d2`. **Nothing was committed or pushed. No pipeline, WATCHER or real Step 0/Step 1 run touched the main tree.
No relay was run. No GPU was used (`CUDA_VISIBLE_DEVICES=""` on every python command). No rigs, no ssh.** The main
tree was only read: four files were copied for one dry run, and its sha256 values were the same before and after.
The repro datasets are synthetic. The dry run printed only regime fields, and the dates in it are masked here. No
draw values were printed.

## Prior record

### Searches run

1. Reused, not redone: the Prior record sections of `READY_STEP0_SYNC_20261128.md` (searches 1-3),
   `READY_STEP0_FIX1_20261128.md`, `READY_STEP0_TESTS_20261128.md`, `READY_STEP0_CODE_20261128.md`, attack 2
   (`/home/michael/tfm_worktrees/sub/20261128-132703-s6f_step0attack2/docs/drafts/step0_repair_v1/ATTACK2_STEP0_REPAIR_20261128.md`,
   "Prior record", searches 1-3) and the design (`/home/michael/tfm_worktrees/_review/step0_design_v1.md`).
2. Added for this pass:
   `/bin/grep -rIlE 'EXDEV|SIGTERM|KeyboardInterrupt|copy-then-remove|/proc/[^ ]*/fd|lost update|step0_landing_refresh'`
   over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_*
   docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/` and the main tree's
   `docs/exchange/`.
   - Hits, all read, none about this subject:
     - `docs/CHAPTER_12_WATCHER_AGENT.md:832` (WATCHER `--stop` sends SIGTERM to the daemon);
     - `docs/exchange/from_beta/X-VOLUME-LIMIT_R2_BETA_REVIEW.md:108,110` and `to_beta/X-VOLUME-LIMIT_R2_ALPHA_REPLY.md:54`
       (sampler timeout);
     - `to_beta/X-LEDGER-RELEASE_R1_..._run_I.md:19` (coordinator has no signal handler);
     - `to_beta/X-PWC-STAGE2_R2_ALPHA_REPLY.md:17`, `docs/PROPOSAL_PWC_LIFECYCLE_FIX_S156_v2_0.md:75,102` (PWC reaping);
     - `from_beta/X-RIG-GPU-FAULT_R1_BETA_REVIEW.md:97`, `to_beta/X-RIG-GPU-FAULT_R2_ALPHA_REPLY.md:84` (rig sampler);
     - `docs/PROPOSAL_EPISTEMIC_AUTONOMY_UNIFIED_v1_3.md:666` (a to-do: add SIGTERM/SIGINT handlers, another component).
3. Read: the runbook and `DOC_UPDATES_STEP0_20261128.md`. Main `logs/e2e_session/OWNER_RULING_step0_build_20261128.txt`
   was not reread. I used attack 2's record of items 1-5.

### Documents that decide or record this subject

| Doc | Where | What |
|---|---|---|
| (main) `OWNER_RULING_step0_build_20261128.txt` | items 1-5 (as attack 2 records them) | F2-A + F3-A, cap 50, four-field landing refresh, Beta after the build |
| attack 2 | K1-K5, N-a | the breaks fixed here |
| `READY_STEP0_FIX1_20261128.md` | B1, B5 | the landing script and the history lock |
| `trse_context_io.py:334-335` (as built) | comment | "the lock file is created on first use and never removed" |
| `READY_STEP0_SYNC_20261128.md` | section 5 | chapter1 suite: 11/12, M2 red, the same at 5c0e8d2 |

### Labels

| Item | Label |
|---|---|
| 1. One dataset read in Step 0 (K1) | ALREADY RECORDED as a break (attack 2 K1); the fix is NEW |
| 2. Ctrl-C / SIGTERM undo (K2) | ALREADY RECORDED (attack 2 K2); fix NEW |
| 3. Cross-filesystem move (K3) | ALREADY RECORDED (attack 2 K3); fix NEW |
| 4. Busy check by command line and open files (K4) | ALREADY RECORDED (attack 2 K4); fix NEW |
| 5. The landing script never removes the lock file (N-a) | ALREADY RECORDED (attack 2 N-a; `trse_context_io.py:334-335`); fix NEW |
| 6. New gates and mutants (K5) | ALREADY RECORDED (attack 2 K5); the gates are NEW |
| chapter1 suite 11/12 (M2) | ALREADY RECORDED (`READY_STEP0_SYNC` section 5; `READY_STEP0_CODE`). A status, not a finding |
| Anything that changes a ruling | none |

### Not searched

The host outside `/home/michael/tfm_worktrees`, `/mnt/scratch` and the main tree; ser8 archives; the private
repository; project files that are not in the repository (including
`claude/TFM_LEARNING_LOOP_OWNER_INTENT_20261124.md`); chat with the owner.

## Set-up

- I copied every changed or new file from s6e (`git -C $S status --porcelain`, without `data/`) byte for byte: 25 files,
  the 10 code/test files plus `docs/drafts/step0_repair_v1/*`. I took the sha256 of all 25 in s6e before the copy and
  here after it. The two lists are identical: `docs/drafts/step0_repair_v1/fix2_copyin_sha256.txt`
  (`2d19f8cc…`; s6e side `data/fix2_setup/sha_source.txt`).
- Mutants ran in a clone outside the repo, `/mnt/scratch/tfm_worktrees/sub/s6g_scratch/clone` (`git clone --shared`
  at `5c0e8d2` plus the 10 files). After the run, `sha256sum -c` passed on the four files that took mutants. A second
  clone, `s6g_scratch/control`, is clean `5c0e8d2` and was used for the chapter1 control. Both clones can be deleted.

## The fixes

Each fix has a reproduction that fails on the s6e code ("before") and passes on this code ("after"). The full
outputs are in `fix2_repro_outputs.txt` (`932d2fa7…`). The scripts are the `fix2_repro_*.txt` files. They run as
text files with `python3 -I`, so no `.py` file sits under `data/`.

### 1. Step 0 read the dataset twice (attack 2 K1)

- **Cause.** `load_draws` read the file at s6e `trse_step0.py:856`, then `dataset_identity` read it again at `:857`. A
  publish between the two reads gave a context built on file A and stamped with file B's sha256 and count.
  `context_matches` then accepted it for B.
- **Fix.** The file is read once (`trse_step0.py:862-875`). The identity comes from those bytes, through the new
  `dataset_identity_from_bytes` (`trse_context_io.py:89`; `dataset_identity` at `:79` now calls it). The draws are
  parsed from the same bytes, through the new `draws_from_records` (`trse_step0.py:778`; `load_draws` at `:769` calls
  it, so its body is unchanged). A guard at `:872` also checks that the parsed draw count equals the identity's
  record count. The missing-file error text is the same as before.
- **Before/after** (`fix2_repro_r1_step0_one_read.pyt.txt`). The repro publishes B (1300 records) right after Step 0
  first opens A (1200 records):
  - before: `n_draws 1200 | identity record_count 1300 | sha256 == B's: True`, `context_matches(B) (True, 'MATCH')`;
  - after: `1200 | 1200 | False`, `(False, 'DATASET_SHA_MISMATCH')`.
- Gates G9-step0 (23 regime fields equal to BASE) and G2/G7 still pass.

### 2. Ctrl-C / SIGTERM left the history file and blocked the rerun (attack 2 K2)

- **Cause.** The s6e `scripts/step0_landing_refresh.py:296-317` caught only `Stop` and `Exception`.
  `KeyboardInterrupt` skipped the clean-up, and SIGTERM killed the process outright.
- **Fix.**
  - SIGTERM and SIGHUP handlers raise `Interrupted(BaseException)` (`:178-183`, installed at `:302`). The old
    handlers are saved and restored at `:521-527`.
  - `except BaseException` at `:476` logs `STOP interrupted: ...`.
  - The clean-up is now a `finally` (`:482`) and runs on every way out. It ignores further signals while it runs.
    It first rechecks whether the replace had already landed before `swapped` was set (`:494`).
  - It then calls `undo_this_run` (`:227`, called at `:502`). That moves the history file this run made into the
    evidence folder, writes `EVIDENCE.sha256`, and prints `RESULT: STOPPED ... [interrupted: <name>]`. The exit is 1,
    or 3 if the replace had already happened.
- **Before/after** (`run_landing_repros.sh`):
  - before, Ctrl-C: the exception escaped, the history and the lock stayed in the tree, there was no RESULT line and
    no EVIDENCE.sha256, and the rerun exited 1;
  - before, SIGTERM: the process died (exit 143) with the history left in the tree, and the rerun exited 1;
  - after, both: `MAIN returned 1`, the history moved out of the tree, the live context unchanged, the RESULT line
    and EVIDENCE.sha256 written, and the rerun exited 0.

### 3. `--evidence-dir` on another filesystem (attack 2 K3)

- **Cause.** `os.replace(hist, ev/...)` (s6e `:310`) raises EXDEV across filesystems, and it ran outside the `try`.
- **Fix.** The new `move_file` (`:186`) copies, fsyncs, checks the sha256, and only then removes the source. It refuses
  to overwrite. `undo_this_run` uses it (`:264`), inside the `finally`.
- **Before/after.** The evidence folder was on tmpfs (`/dev/shm`) and the tree on ext4, with a stop after the carry:
  - before: `OSError [Errno 18] Invalid cross-device link`, the history and the lock left, no RESULT line, and the
    rerun exited 1;
  - after: exit 1, `RESULT: STOPPED`, `history.not_landed.json` in the tmpfs folder, no history in the tree, and the
    rerun exited 0.

### 4. The busy-process check saw only working directories (attack 2 K4)

- **Cause.** The s6e `running_in_tree` (`:92-110`) matched only when a process's cwd was inside the tree. WATCHER started
  from `~` was missed.
- **Fix.** `running_in_tree(root, watched=())` (`:123`) now lists a process in two cases:
  - its command line matches `RUNNING_RE` (`:59`, now `watcher_agent|window_optimizer|trse_step0|run_pipeline`), and
    any one of these holds: its cwd is in the tree (`:157`); an argument resolves to a path in the tree (`:159-168`);
    or it has a file in the tree open, read from `/proc/<pid>/fd` (`:170`);
  - or, whatever its name, it has the live context, the history file or the lock open (`:153`; the call is at `:320`).
- **Before/after** (`r4_busy.sh`). Every fake process was started from `~`:
  - argv naming `<tree>/trse_step0.py`: before passed, after stopped;
  - argv naming `<tree>/agents/watcher_agent.py`: before passed, after stopped;
  - a plain sleeper holding the live context open: before passed, after stopped;
  - `window_optimizer.py` of another tree, holding `<tree>/daily3.json` open: before passed, after stopped;
  - control, `trse_step0.py` of another tree: before passed, and after also passed. There is no false stop.

### 5. The stop path removed the lock file (attack 2 N-a)

- **Cause.** s6e `:312-313` unlinked the lock file. A writer waiting on the old inode and a new writer then locked two
  different files, so one update was lost.
- **Fix.**
  - The landing script never removes a lock file. `made_lock` and the unlink are gone, and the log says
    `lock file left in place (git-ignored, never removed)` (`:267`). The ignore rule is `.gitignore:48`, and the
    rerun does not check the lock.
  - The history file is moved under the same flock the writers take (`_try_history_lock`, `:202`, waiting up to 60 s).
  - The move happens only if every entry in the file is a carried legacy entry (`:259`). If another writer added an
    entry, the file is left in the tree and the log says `LEFT in the tree ...; report`. Nothing a writer wrote is
    taken out of the tree.
- **Before/after** (attack 2's lost-update case, driven through the landing stop path). Writer A holds the lock across
  the stop, and writer B appends after it:
  - before: entries `{'holder': 1, 'legacy': 40}`, so `late` was **lost**;
  - after: `{'holder': 1, 'late': 1, 'legacy': 20}`. Every entry was kept, and the lock file is the same inode.

## 6. Tests: new gates in `tests/test_step0_trse_repair.py`

The new gates sit at `:1802-2004` and are listed in `GATES` at `:2074-2082`. The landing child at `:1425` gains these
modes: `ctrlc`, `sigterm`, `live_change`, `lock_race`, `loader_refuses`, `cand_sha`, `cand_count`, `cand_cutoff` and
`cand_params`. `run_landing_res` (`:1534`) returns the whole RESULT. `run_landing` keeps its signature.

| Gate | What it binds |
|---|---|
| K1-oneread | publish after the first open: `n_draws` = stamped count, the sha256 is A's, and B is refused |
| K5-carryfail | real `trse_step0.py --force` with a failed carry: exit 1, the context byte-identical, "context NOT overwritten" (M7) |
| K4-busy | cwd in tree (`-m agents.watcher_agent`), argv from `~` (two cases), open live context, open file in tree: each stops; another tree's process does not |
| K5-guards | candidate sha / count / cut-off / params edited, the live context changed before the swap, the loader refuses: each stops at its own named check (exit 1, or 3 for the after-check) |
| K2-interrupt | Ctrl-C and real SIGTERM: exit 1, RESULT: STOPPED naming the signal, history in the evidence, lock inode unchanged, rerun exit 0 |
| K3-xdev | evidence on `/dev/shm` (ERROR, never PASS, if it is the same filesystem): stop, cross-filesystem move, rerun exit 0 |
| Na-lock | A + B + 20 legacy entries all kept; the lock is never removed; "LEFT in the tree" reported |
| K5-atomic | `write_json_atomic` gives a new inode, and an open reader keeps the old whole file (M5) |

### Mutant table

Runner: `fix2_mutant_runner.sh.txt` (`3392bb30…`). Results: `fix2_mutants_result.txt` (`42bf021e…`). Every mutant was
applied in the clone, only the named gates were run, and the file was then restored. The sha256 check passed after
both runs.

| Mutant | Result | Killed by |
|---|---|---|
| M1 `running_in_tree` returns `[]` | **KILLED** (survived attack 2) | K4-busy |
| M2 no "live unchanged just before the swap" check | **KILLED** (survived) | K5-guards |
| M3 no candidate sha256 = pointer check | **KILLED** (survived) | K5-guards |
| M4 no candidate cut-off check | **KILLED** (survived) | K5-guards |
| M5 `write_json_atomic` is a plain `open(path,"w")` | **KILLED** (survived) | K5-atomic |
| M6 `LOCK_SH` | killed | F1-lock |
| M7 **Step 0 drops `return 1` after a failed carry** (`trse_step0.py:913`, s6e `:896`) | **KILLED** (survived) | K5-carryfail |
| M8 no record_count compare | killed | G5-unit, G8-gap8 |
| M9 no "Step 1 loader accepts it" after-check | **KILLED** (survived) | K5-guards |
| M10 (attack 2: lock not removed on a stop) | n/a: that is now the fixed behaviour; inverted as M10r and M10s | |
| M10r undo unlinks the lock file before taking it | killed | K2-interrupt, Na-lock |
| M10s undo unlinks the lock file after the move | killed | K2-interrupt |
| M11 WATCHER freshness ignores params | killed | G5, F1-params |
| M12 write-back `context_accepted` always True | killed | G4 |
| M13 Step 0's own freshness ignores params | killed | G5-script |
| M14 Step 0 reads twice again (`dataset_identity(path)`) | killed | K1-oneread |
| M14b two reads and no count guard (the s6e code) | killed | K1-oneread |
| M15a busy check: argv match off | killed | K4-busy |
| M15b busy check: open-in-tree match off | killed | K4-busy |
| M15c busy check: watched-file match off | killed | K4-busy |
| M15d busy check: cwd match off | killed in run 2 (it **survived** run 1; I then added the cwd-in-tree case to K4-busy) | K4-busy |
| M16 no `except BaseException` | killed | K2-interrupt |
| M17 no SIGTERM handler | killed | K2-interrupt |
| M18 the move is `os.replace` again | killed | K3-xdev |
| M19 the undo is skipped | killed | L1, K2, K3, Na-lock |
| M20 the undo moves out another writer's entries | killed | Na-lock |
| M21 the undo takes no lock | killed | Na-lock |

**All 27 applied mutants are killed.** Run 1 used the test file before the K4-busy cwd case was added. Only the five
busy-check mutants were rerun on the final test file (all killed). The other mutants' gates did not change.

## Runs

| Suite | Result |
|---|---|
| `tests/test_step0_trse_repair.py`, full | **38/38 PASS, HYGIENE PASS** (`git status --ignored` equal, main tree equal; nothing written under `data/` during the run), 6 min 0 s. Log: `fix2_suite_run_38of38.txt` (`f70a3044…`) |
| `tests/test_watcher_safety_repairs.py` | COMPLETION SENTINEL: PASS |
| `tests/test_step1_screen.py` | COMPLETION SENTINEL: PASS |
| `tests/test_window_anchor_brief2.py` | COMPLETION SENTINEL: PASS |
| `tests/test_miner_skip_switch.py` | 32/32 gates PASS; 48/48 mutants KILLED; RESULT: PASS |
| `tests/test_chapter1_p0_corrections.py` | without the dataset at the root: FAIL (`FileNotFoundError: 'daily3.json'`). With copies of the three dataset files at the root (removed after): **11/12, only M2 red**. **Control at 5c0e8d2** (clean clone, same files): the same verdicts line for line. Not from this change; known status (ALREADY RECORDED) |

The logs are in `data/fix2/logs/`: the chapter1 runs `018931e4…` (fix2) and `1da86d59…` (5c0e8d2), and the others
listed by sha256 there.

- **Dry run on copies of the live files** (`data/fix2/dry/dry.out`, `a8d6151b…`): exit 0.
  - All four fields MATCH (`short_persistence`, `0.8275`, `True`, `18068`).
  - The carry kept 20 and trimmed 0.
  - The new context is fresh by identity, and Rule A is ACTIVE.
  - The main tree's `trse_context.json` and `daily3_current.json` had the same sha256 before and after.
- **Rule A byte-identical to 5c0e8d2**, extracted by me with `git show 5c0e8d2:`:
  - bayesian BASE `:645-693` and patched `:637-685`: sha256 `0d2850b4…` on both sides;
  - partition BASE `:3015-3035` and patched `:3017-3037`: sha256 `ca54bafc…` on both sides.
  - Both files are byte-identical to s6e. G9-diff passes.
- **Names and signatures.** Every existing name and signature is kept. `load_draws`, `dataset_identity`,
  `running_in_tree(root)` (`watched` is optional), `run_landing` and `main(argv)` all still exist. The new names are
  `dataset_identity_from_bytes`, `draws_from_records`, `move_file`, `undo_this_run`, `Interrupted` and
  `run_landing_res`.
- `find data -name '*.py'` is empty, and `data/` has no symlinks. I deleted the repro copy trees.

## Landing file list (sha256 now)

Owner-by-hand files (owner_land): `agents/watcher_agent.py`, `agent_manifests/trse.json`.

| File | Status | sha256 |
|---|---|---|
| `trse_context_io.py` | new; **changed this pass** (item 1) | `c802ed27915e3b51b421bd65cb4b67716f60d4ea8eae96d790b2d521e9176e4a` |
| `trse_step0.py` | modified; **changed this pass** (item 1) | `7b80a7e00f32063ca545cb226443398aefcf3672887b16333d1c686b3fdd412b` |
| `scripts/step0_landing_refresh.py` | new; **changed this pass** (items 2-5) | `15a1d768a239cc92786508b98ac44ac9db0963c896b8f4868412e710750bc2f8` |
| `tests/test_step0_trse_repair.py` | new; **changed this pass** (item 6) | `3aa37c3f71d179c73163ef964477a0689306cf6353578bdf4739ead341b5871a` |
| `window_optimizer.py` | modified; as s6e | `32a372579085d2eb29b3440f031e830896110b1b200cfb85cbd0673ac5b872ec` |
| `window_optimizer_bayesian.py` | modified; as s6e | `c0f5dec9805e417ee3e0abda5cba86edcf0e3ae53983a4b1343a4ebb12423ad6` |
| `window_optimizer_integration_final.py` | modified; as s6e | `37c2b7b4107587fe9eb503d9d859396f067ad11931ca62deb35248b00647aa09` |
| `agents/watcher_agent.py` | modified; as s6e; **owner by hand** | `c5c5229fecdf8716cbc3697c5ef9b780d592c141aa70929ebd3aba366e4cda11` |
| `agent_manifests/trse.json` | modified; as s6e; **owner by hand** | `d668087ad9838f663874b0889fec019fd427bfcfe376051b3accb8efbd948352` |
| `.gitignore` | modified; as s6e | `4b79553e7c95d1d697989b570c66e141c8fe422845a41bba1b732429d9119e7e` |
| `docs/drafts/step0_repair_v1/READY_STEP0_FIX2_20261128.md` | new (this report) | (not self-hashed) |
| `docs/drafts/step0_repair_v1/RUNBOOK_STEP0_LANDING_REFRESH_20261128.md` | **changed this pass** (stop paragraph) | `99751c443383bc3406fe8d1b811bf1238edcb714ca3f2bfb7560adc83b6145c2` |
| `docs/drafts/step0_repair_v1/fix2_copyin_sha256.txt` | new | `2d19f8ccdb3f011297f6623389eb3c1298fdb9327776b859031a006055c62de5` |
| `docs/drafts/step0_repair_v1/fix2_mutant_runner.sh.txt` | new | `3392bb303c822efe3510187abdf373b0f9bab4fcb866b72c8d334dc0fceb48f7` |
| `docs/drafts/step0_repair_v1/fix2_mutants_result.txt` | new | `42bf021e206f6e73e47bd968b62e0de6864bae3ab8c4652b054c503e70170761` |
| `docs/drafts/step0_repair_v1/fix2_repro_outputs.txt` | new | `932d2fa7f288c790831e20984474f4c5894476bef8c865cea0e6c919e1f03de2` |
| `docs/drafts/step0_repair_v1/fix2_repro_mktree.pyt.txt` | new | `e4749863bfc20b16478c1a1984d7da205dd4e5323f8af1afc612709d357656fd` |
| `docs/drafts/step0_repair_v1/fix2_repro_r1_step0_one_read.pyt.txt` | new | `e77f91ba3e148f4e993691c510fdcd1d86030822b31b0bae392cd37e8b0e2bb2` |
| `docs/drafts/step0_repair_v1/fix2_repro_r4_busy.sh.txt` | new | `450179c8f365b6a75e7c7656a28ff7262e9e60c919125cced647742f417a714a` |
| `docs/drafts/step0_repair_v1/fix2_repro_r_land.pyt.txt` | new | `a3ab0423071d5cdc4772811e88875d518f3856cb0ae582a28e1d5038cc71bd54` |
| `docs/drafts/step0_repair_v1/fix2_repro_run_landing_repros.sh.txt` | new | `9c18b90524400a580615b9515a00a8d3b4a914788031f5e06629492e1718bbd0` |
| `docs/drafts/step0_repair_v1/fix2_suite_run_38of38.txt` | new | `f70a3044493afbe850e613d40478a8083ec2e85dca1dab6142fab3fd40433257` |
| `docs/drafts/step0_repair_v1/DOC_UPDATES_STEP0_20261128.md` | as s6e | `050a3e3486d042c81367ee9736af16846c66711807fac6fde97493fd54eff315` |
| `docs/drafts/step0_repair_v1/READY_STEP0_CODE_20261128.md` | as s6e | `64b515c61ea615c71457379833365573d41f9738e1022b94292935d8dddcab9c` |
| `docs/drafts/step0_repair_v1/READY_STEP0_FIX1_20261128.md` | as s6e | `fbb2026c9250652cda117651659d8a5ed35352a2f44c9397f4ab48bce73fd8c1` |
| `docs/drafts/step0_repair_v1/READY_STEP0_SYNC_20261128.md` | as s6e | `a4d1eba3120263fc88bc5e8b4f7f9e9098a2067128b4ba85d8e81ffa88031170` |
| `docs/drafts/step0_repair_v1/READY_STEP0_TESTS_20261128.md` | as s6e | `5587e4972d953b19c7ad4e60736ea41bfeaa7b1f5522f436be0154ee94d14a83` |
| `docs/drafts/step0_repair_v1/mutant_runner.py.txt` | as s6e | `c34d435e8d76e9f2d46784034d7f1c97e64a2dd6dbf2d907e5103db3b539be87` |
| `docs/drafts/step0_repair_v1/mutant_runner_sync.py.txt` | as s6e | `4105653b8a4bfa747e12ee54f7c1f814239f8796d205b6f9a18e59112940b0e7` |
| `docs/drafts/step0_repair_v1/mutants_result.txt` | as s6e | `97a4f53adc4493017ba8b5164c5cbb70495c515350e586319a4f12815b45355c` |
| `docs/drafts/step0_repair_v1/shadow_reference_build_NOT_FOR_LANDING.diff.txt` | as s6e | `110e2524d6060ccbf8dd6da433f9a28c0ef0a79ebb3d877b435a651835e4748c` |
| `docs/drafts/step0_repair_v1/sync_copyin_sha256.txt` | as s6e | `914a26287e40b08906670693f11ff990a92b4b24f2cc7c6fd423ef268a0b6f9f` |
| `docs/drafts/step0_repair_v1/sync_mutants_result.txt` | as s6e | `e4ee1d78585b6e8baad31827dba3f775957011041fa68ab9db4f4f2421153a8d` |
| `docs/drafts/step0_repair_v1/sync_rule_a_bytes.txt` | as s6e | `f4a6f01f62a9d0ff5ff665229f8828965d30ea825cd649b27075c5531ea52cb8` |
| `docs/drafts/step0_repair_v1/sync_run_fixed_30of30.txt` | as s6e | `1976e61779993a2f9839c9be67d40ada9d484af5c289a3e0de1da74f551a5433` |
| `docs/drafts/step0_repair_v1/sync_run_on_5c0e8d2_3of30.txt` | as s6e | `eb2a2246043b0f0a830c5f90e7b74bf4ce2e14dfc447e46ab288591eaf278139` |

The `data/fix2/` and `data/fix2_setup/` folders are not for landing: repro outputs, evidence folders, logs and the
dry run.

## Open, for the lead

1. **This code changed after attack 2.** CLAUDE.md asks for an attack agent that did not write the code before any
   Beta round. That has not happened for this pass's changes. They are in `trse_step0.py` (one read),
   `trse_context_io.py` (one helper) and most of the landing script's stop path and busy check.
2. **The busy check can now stop for a harmless process.** Any process that holds the live context, the history file
   or the lock open stops the refresh (`:153`), whatever its name. An open editor on `trse_context.json` would do it.
   The refresh stops with exit 1 and the live file byte-identical; the log line names the pid. I judged a false stop
   safe and a missed writer not. Owner's call if this is too strict.
3. **A stop can now leave the history file in the tree.** If another writer added an entry (or holds the lock for more
   than 60 s), the history file stays in the tree, the log says `LEFT in the tree ...; report`, and a rerun is then
   blocked by the "no history file yet" precondition. This is by design (nothing a writer wrote is removed), but the
   owner then has to look before rerunning.
4. **The interrupt exit code is 1** (3 after the replace), not 130 or 143. The runbook exit table still holds, and the
   runbook stop paragraph has been updated.
