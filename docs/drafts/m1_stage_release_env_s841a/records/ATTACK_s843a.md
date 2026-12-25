# ATTACK s843a: the moved card line of the stage tool

**BREAK 0, GAP 1, NIT 1. Ready to land: yes.** Base: e08f9ba644ac26539ce91c08cf7dad38e92a5394, plus
`package_i6_land.diff`, plus `package_s841a.diff`; both apply cleanly. `SHA256SUMS_lead`: all inputs match.

## Prior record

Searches (this worktree's tree at `e08f9ba` with the two diffs):
- `grep -nE "stage_release|CUDA_VISIBLE|card setting"` over `docs/TODO_CONSOLIDATED.md`, `BACKLOG.md`, `LEADS.md`, `PROJECT_FILE_CATALOG.md`
- `grep -lE "stage_release|CUDA_VISIBLE"` over `docs/TB_RULING_*`, `PROPOSAL_*`, `CHAPTER_*`, `*_AUDIT.md`: 9 files, on names only, not read further
- `grep -rlE "stage_release.*CUDA|CUDA.*stage_release|CUDA_DEVICE_ORDER" docs`: one file, `CHAPTER_3_ALIGNMENT_AUDIT.md`, not read further
- code: every write to `os.environ`, every child start and every file naming `stage_release`

| Item | Label |
|---|---|
| Importing the stage tool hid the card from steps | ALREADY RECORDED: `READY_s841a.md` |
| GAP-1: the practice learner's way has no test | NEW in what I searched |
| NIT-1: the learner drops `CUDA_DEVICE_ORDER` | NEW in what I searched; older than this package |
| LightGBM through OpenCL is not hidden by the setting | ALREADY RECORDED: `docs/TODO_CONSOLIDATED.md:263` |
| KX0 crashes | ALREADY RECORDED: `READY_s841a.md` |

Nothing CHANGES A RULING. Not searched: `docs/exchange/`, `logs/`, VM101, SER8, the private repository, project files outside it.

## 1. What each child gets

"Same" means the setting its parent was started with. M = measured with a small program as the child, R = read.

| Place | Child | Old line | New line |
|---|---|---|---|
| `watcher_agent.py:3927`, `:3947` | every step | empty after an approval in a practice workspace, if it was not set | same (M, KE8); Steps 2-3 also get rig names, no card setting (R) |
| `watcher_loop.py:1920` | Chapter 13 grade | empty in practice, if not set | same (M) |
| `watcher_loop.py:1114` | Chapter 13 `--help` | as above | same (M) |
| `run_practice_loop.py:312-317` | practice learner | empty, if not set | same (M) |
| `watcher_dispatch.py:208` | selfplay | same unless the tool was imported before | same (R) |
| `chapter_13_triggers.py:868` | standalone steps | same | same (R) |
| `chapter_13_orchestrator.py:318` | LLM server script | same | same (R) |
| `make_loop_workspace.py:166` | resolver | always empty, on purpose | always empty (R) |
| `step23_endpoints.py` | none; it only reads the environment | - | - |

The remaining children there are `git` and the notice script. "M" was run with not set, `0` and empty. I found no way left for a different
`CUDA_VISIBLE_DEVICES`, including imports inside functions.

**NIT-1 (older, not this package).** The learner gets a short list of settings (`run_practice_loop.py:312-316`).
`CUDA_DEVICE_ORDER` is not on it (M: the runner had it, the learner did not). On a machine with two cards the same
number could then name the other card. With one card it changes nothing. `LD_LIBRARY_PATH` and `HOME` are dropped too;
I did not test whether a step on VM101 needs them.

## 2. Who could now open the card

Each entry was imported once in a fresh `python3`, with made-up `torch`, `cupy`, `lightgbm`, `xgboost` and `catboost` that log every load and call.

| Program | Loads, old and new alike |
|---|---|
| stage tool, workspace builder, K4, scraper, `watcher_loop`, practice runner, `watcher_agent`, `watcher_dispatch`, Chapter 13 (both files) | none at import |
| `prediction_generator`, which the loop imports for the pool size (`watcher_loop.py:912`) | `torch` and `cupy`; **no card call**, also when the pool size is really asked for |
| pre-grade (`practice_pregrade`) | reads files only (R) |

- The learner is the one process that holds `torch` and `cupy` beside a training and could now see the card. It makes no
  card call there. The loop on real draws already does the same.
- Chapter 13 loads a model only for its root-cause work: the neural net to the CPU, the canonical bundle with
  `device="cpu"`, and attribution follows the model's device (R). In practice the loop waits for the grade child
  (`p.wait()`), and the runner grades the candidate after the learner has ended, so it does not run beside that workspace's training.
- Limit: made-up libraries show what our code asks for, not what the real libraries do by themselves on VM101.

## 3. The program itself

Ten runs with the old line and ten with the new, setting not set, with a made-up first project module that writes down what it sees. As a file and as `-m`:

| Call | First project import saw, old and new |
|---|---|
| normal; `--real` with a made-up config | empty (hidden) |
| `--real` without config (exit 2); wrong argument (exit 2); `--help` (exit 0) | no project module loaded |

The card is hidden wherever it was before.

## 4. The builder's other modules

His sentence is right. Measured at import: `prediction_generator` sets `ROCM_PATH`, `HIP_PATH` and
`CUPY_CUDA_MEMORY_POOL_TYPE`; `window_optimizer` sets two `KMP_*` values. None chooses or hides a card. On hosts named
`rig-6600*` more is set (R), again no card choice. With the made-up libraries the `KMP_*` values still appear, so they do not come from those five.

## 5. The two tests

| Broken on purpose | KE8 | KE9 | item 54 file |
|---|---|---|---|
| old line back | red | green | not run |
| approval way only (setting emptied after the import in `watcher_agent.py`) | red | green | not run |
| practice learner way only (setting emptied in `launch_learner`) | **green** | green | **46 passed** |

**GAP-1.** The learner's way works now (section 1), but no test I ran goes red if it breaks again. The item 54 test only
uses a setting that is already filled, so it cannot see "not set" turning into "empty". A test would take about 12 to 15
lines in `test_stage_release_k3.py`: import the runner in a fresh `python3`, call `launch_learner` with KE8's small
program as the interpreter, and compare the three values. Nothing was built. It need not hold the landing.

## Runs

| File | Result |
|---|---|
| `tests/test_stage_release_k3.py` (script) | 15 of 15 gates; control KX0 crashes as the builder said; 0.08 GB |
| `tests/test_practice_loop_item54.py` | 46 passed, 0.56 GB |

- One test process at a time; nothing killed for memory. Both files were checked for real paths first: every dataset,
  pointer, ledger and seal path is in a made-up temporary folder. The lane A file that item 54 imports has two `/home/michael` hits, both comments.
- The first item 54 start did not collect (the `tests` folder was not on the import path); with `PYTHONPATH=tests` it ran.
- The temporary trees had their own `git init`, as in READY_s841a. No step, training or GPU job was run. That a training
  now uses the card on VM101 is expected, not shown.
- Every test file that names the tool is in the builder's proof list. No file pins the old file's hash.
- Proof and scratch folders: none left; the one temporary folder was removed.
