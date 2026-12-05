# s60x Part 2: attack on s58h combined hash patch, section 1 only (2026-12-02)

Fork of attack s60x. It did not write any of the build. Clone: `logs/s60x_part2/clone` (`git clone --shared` of the
s60x worktree, `git checkout d6b4235`, `git status` clean), then `git apply HASH_POLICY_COMBINED_20261202.patch`
(sha256 `3c9dacca69d6602ab88fbf2d468218054943ab76fd66cbfb2c416e92c76eedcf`, rc 0, 16 files). No product code
written. Mutants ran only as `.src` copies, which the s58h harnesses execute. One temporary test copy,
`tests/_s60x_b1b6_mut.py`, was made in the clone and then removed by the runner. Nothing committed or pushed. No
pipeline, GPU, rig, ssh, relay or `scripts_coordinator.py` was used. `CUDA_VISIBLE_DEVICES=""`. All of these are
plumbing faults. None of them says anything about TFM's hit rate.

## Prior record

**Searches** (in the clone; `SC` = the CLAUDE.md scope: `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_*
docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md
docs/LEADS.md docs/exchange`). Command: `/bin/grep -rl -i -E -- PATTERN $SC`. The hit lines were then read.

| Pattern | Hits, as read |
|---|---|
| `Step1DatasetHashMismatch\|_step1_dataset_precheck\|split_read_hash` | none |
| `O_NONBLOCK\|S_ISREG\|mkfifo\|named pipe\|FIFO` | Chapter 13 progress "FIFO History Pruning" (another subject); `TB_RULING_S178_KPI_GOVERNANCE.md:313` (PIPE_BUF, another subject) |
| `_input_path_for_record\|realpath` | `exchange/to_beta/X-ITEM4C_R4_ALPHA_REVIEW_REQUEST_code.md:75-88` (ramdisk realpath guard, another subject) |
| `G-STEP6-SAME\|gate_step6_same` | X-SELFPLAY-NN R1/R3 requests and the R2 Beta review: the gate's origin. The set-aside is not there |
| `run_with_config\|--config-file` | `TODO_CONSOLIDATED.md:145`, `:287` (writes `[]`, Ch1 §17.3); `CHAPTER_1_AUDIT_v1.md:209`, `:222`, `:465-470`. None is about a dataset hash |
| `run_frozen_dataset_sha256` | `CHAPTER_9_GPU_CLUSTER_INFRASTRUCTURE.md` (the function's description) |

I also read s58h `READY_HASH_POLICY_COMBINED_20261202.md` (Prior record, §0, §1, §3, §4, FOR BETA). I grepped
s56y `ATTACK_HASH_FIXUPS_20261202.md` for `unreadable|symlink|writer|config-file|fstat|S_ISREG` and read the hits
(`:53`, `:134`, `:217-222`, `:271-277`).

**Not searched:** the host, ser8 archives, the private repository, project files outside the repository,
`docs/drafts/` beyond the files named here, and the s49x, s50x and s52x attacks beyond their listing.

Labels are in the table below.

## Findings

| Id | Label | file:line (clone) | What | Reproducer | Result | Prior record |
|---|---|---|---|---|---|---|
| P2-1 | **WEAK (tests)** | `window_optimizer.py:766-768` | The rule "frozen dataset that cannot be opened: raise before dispatch" has no gate. Mutant MP1 (`if frozen_sha: raise` → `if False: raise`, which returns `(None,None,None)` and dispatches) passes B2, W2 and W2R | `p2_mutants.py <clone> MP1_FROZEN_UNREADABLE_PASSES` | **SURVIVED** (`out_mutant_MP1_*.txt`) | NEW. s58h §1.1 states the rule but has no gate for it |
| P2-2 | **WEAK (tests)** | `selfplay_orchestrator.py:1480` | B9_SOURCE_KINDS cannot tell `S_ISREG` apart from "reject char devices and directories only". Mutant MQ4 reads and hashes FIFOs and sockets, and passes every case: regular, 2 MiB, prefix, FIFO with no writer, `/dev/zero`, directory, int fd, procsubst, e2e procsubst. No case has a FIFO or socket with a live writer | `p2_mutants.py <clone> MQ4_FIFO_READ` | **SURVIVED** | NEW |
| P2-3 | NOTE | `selfplay_orchestrator.py:1475`, `:1488` | The emit probe opens a named FIFO for reading. A writer blocked in `open()` is released, then gets SIGPIPE when the probe closes (writer rc **-13**). Its bytes reach no reader. Without the probe, the writer stays blocked (measured, 1 s) | `p2_b9_kinds.py <clone>` case W/W0 | as stated | NEW. s56y G1 covered a FIFO with no writer only. Selfplay only (not a WATCHER step) |
| P2-4 | NOTE | `prediction_generator.py:1115` | B6 takes the real path at **record** time, while the hash was taken at **read** time. `hist.json` → `A.json` is read and hashed, then re-pointed to `B.json` before the record. The entry then has `file: "B.json"` with A's hash: two files in one entry. With the spelling as given, it would read `hist.json` | `p2_b6_symlink_swap.py <clone>` | `file_named_is_B: true`, `hash_is_A: true` | NEW (s56y F4 was the spelling of one file) |
| P2-5 | NOTE | `window_optimizer.py:757-762`; `miner/dataset_authority.py:671` | The precheck fails open in two cases. (i) The path is spelled other than `frozen.path` (`abspath` compare): a symlink spelling of a changed frozen file is not checked (case E). (ii) The import of `miner.dataset_authority` fails (`except Exception` → not frozen): a changed file is not checked (case F). **`main()` cannot reach either.** All four call sites (`:2240`, `:2310`, `:2330`, `:2350`, the only non-test, non-`apply_*` callers) come after `args.lottery_file = _p05_frozen.path` (`:2230`), and that freeze already imported the module | `p2_step1_precheck.py <clone>` E, F, H; `p2_static_step1.py` | as stated | NEW (status for direct in-process callers only) |
| P2-6 | NOTE | `window_optimizer.py:763-765` | If the frozen file is replaced by a FIFO with no writer, the precheck `open()` blocks without limit. This is before dispatch. At `d6b4235` the split's `open` would block the same way, after the search | `p2_step1_precheck.py` G | blocked > 5 s | NEW, pre-existing class |
| P2-7 | NOTE | `window_optimizer.py:1407`, `:1660`; `:1089` | `run_with_config` has no hash and opens the dataset at `:1660`. The window search gets `lottery_file` (`:1089`) and re-reads it, unchecked, after the precheck | `p2_static_step1.py` | `mentions_sha256: false`; `optimize_window(dataset_path=lottery_file…)` | **ALREADY RECORDED**: s58h READY §1.1 "Still not caught" (both) |
| P2-8 | NOTE | `selfplay_orchestrator.py:1480` | Mutant MQ5 (type test on `os.stat(source)` by path, not `os.fstat(fd)`) survives. It differs from the real code only if the path is swapped between `open` and `stat`. No deterministic gate is possible without a hook | `p2_mutants.py <clone> MQ5_PATH_STAT` | SURVIVED (equivalent outside the race) | NEW, no action |
| control | — | `selfplay_orchestrator.py:1475` | MQ6: `O_NONBLOCK` removed, `S_ISREG` kept | `p2_mutants.py <clone> MQ6_NO_NONBLOCK` | **KILLED** ("fifo_no_writer … did not return in 60 s") | — |

### Checked, no finding
- **(a) A normal frozen run.** Case A: the bytes are returned, and `sha == frozen`. Case B: a file changed after
  the freeze raises `Step1DatasetHashMismatchError`. Case C: a frozen file that was removed raises
  `FileNotFoundError`. Case D: not frozen and unreadable gives `(None,None,None)`, and the split reads the file at
  `:1270-1272`.
  - Every call to `run_bayesian_optimization` is in `main()`, after the freeze (`p2_static_step1.py`).
  - After the precheck (`:966`), the only call that reads the file is the fallback `_read_json_bytes(lottery_file)`
    at `:1271`, which runs only when `_lottery_raw is None`. That cannot happen when frozen, because frozen and
    unreadable raises.
  - The TRSE identity (`:1358`) uses `_lottery_raw`.
  - In a frozen run, the split, the record and TRSE therefore use the checked bytes. The search does not
    (P2-7, recorded).
- **(b) B9.**
  - Regular file with `O_NONBLOCK`: sha returned; size, mtime and content unchanged. The access time was updated,
    as on any read.
  - Symlink to a FIFO: `null`, at once.
  - File replaced by a FIFO between `_load_survivors_raw` and emit: `null`, at once (`p2_b9_kinds.py` R, S, X).
- **(c) B6 path.** A hard link gives one file two spellings, but two different files never get one spelling, apart
  from P2-4.
- **(d) G-STEP6-SAME set-aside** (`tests/test_selfplay_nn.py:1559-1570`). It does not weaken the gate's subject.
  - For both current-Step-6 runs, it checks the 4 appended entries: roles in order, exact key set, and hash equal
    to the sha256 of each file. A product change that adds, drops or reorders an entry stays red.
  - The legacy `inputs[:2]` are kept and still compared with the pinned Step 6 (`a == c`, `:1573`).
  - The values of `file` and `required` are not checked there. The B6 gate in `tests/test_hash_policy_b1_b6.py:807-836`
    checks the file spelling.

## What was run (once each, side by side, 2026-12-02)

- 14:17:58 start, all 8 jobs side by side: `p2_step1_precheck`, `p2_static_step1`, `p2_b9_kinds`,
  `p2_b6_symlink_swap`, and the 4 mutants. The last ended at 14:19:08 (`run_times.txt`).
- **Rerun of two reproducers, after harness bugs** (listed in `run_times.txt`):
  - `p2_step1_precheck` cases B, E and F edited an anchor that matched nothing, so the file was unchanged.
  - `p2_static_step1`'s grep filter dropped every line, because the clone sits under `logs/`.
  - Both were fixed and rerun once, ending 14:19:26. The outputs here are from the rerun.
- **No suite was run in full.** The mutants ran only gates B2, W2 and W2R (b1_b6) and B9_SOURCE_KINDS (hash_fields).
- Nothing started `scripts_coordinator.py`.

## UNVERIFIED
- That a WATCHER Step 1 run on the real fleet passes the precheck. This was shown in process with a local freeze,
  not on the fleet.
- Whether any operator feeds selfplay `--survivors` from a named FIFO (P2-3).
- Real cost of the precheck on real dataset sizes. It is one extra read of a file of about 100 kB, by the s54x
  measure of the NPZ; not measured for the dataset.

## Should anything here stop the patch going to Beta?
No. P2-1 and P2-2 are missing gate cases, each one line of test: frozen and unreadable before dispatch; a FIFO
with a live writer. They can be added before Beta or carried as FOR BETA items. P2-3 to P2-8 are notes.
