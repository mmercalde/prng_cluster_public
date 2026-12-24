# READY s616a: B161 fix round 2 of 2, tests only (`tests/test_discovery_boundary.py`)

Base: eb11b1b902b2fcd89317cd3c74960e6df0755d99 (`git rev-parse HEAD` first: equal)
Builder: Claude build agent, on the Kamrui, CPU only, 2026-12-23. Nothing is committed. No production file is changed in this round. Nothing here measures hit rate.
Proof and scratch folder: `~/s616a_scratch/` (clones `new`, `before`, `v1`, `v2`; scripts and logs).
STOPPED-MEMORY: none.

**Result: G-NONSCREEN is green with B161 in the tree. All 28 gates pass, each run by itself. Q2e is detected for its own reason again, and three new mutants are detected. The lead has nothing to fill in.**
**Not run here:** the whole file, and 81 of its 86 mutants. That is the VM101 proof. Expected there: `GATES 28/28`, `MUTANTS 86/86 DETECTED`, sentinel PASS.

## Prior record

**Searches run** (worktree at BASE):
- `git log --oneline -8 -- tests/test_discovery_boundary.py`: four commits, `9b735e2`, `70dedf8`, `c265d3c`, `56c5ee7`. I read the file's diff in `c265d3c` and `70dedf8`, and the to-do list part and file summary of `9b735e2`.
- `grep -nE` for rows B161 and B186 in `docs/TODO_CONSOLIDATED.md`: lines 427 and 452, read.
- `grep -rlE "G-NONSCREEN|B161|test_discovery_boundary"` over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (this covers `TB_RULING_REQUEST_*`), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange`, `docs/drafts`: hits only in the to-do list, `docs/exchange` and `docs/drafts`. I read the matching lines of eight of them, not all.
- `grep -rl` over `docs/` for `_register_nonscreen_hunks`: 0 files. The `docs/drafts/` READYs of the B186 re-pin are not in the repository; row B186 places them in the lead's inbox (`cx/cx-gnsd/`).

**How earlier changes were registered:**

| Way | What was registered | Commit that registered it |
|---|---|---|
| By text, in the commit that lands the change | item 7 U4 (`_strip_item7_u4`) | `c265d3c` |
| By landing sha and line offsets (`_NONSCREEN_HUNKS`), in a later test-only commit | Land 8 `70dedf8`, B39 `75b4e8c`, B123 `e170f9b`, B160 `59256bd`, U-34 `f7546c4` | `9b735e2` (row B186) |

`70dedf8` itself registered nothing. It changed only a trial count in this file, and G-NONSCREEN stayed red until `9b735e2` (`docs/drafts/step1_land_20261208/STAGE_REPORT.md:44`).

| Item | Label |
|---|---|
| G-NONSCREEN reds on an unregistered Step 1 change | ALREADY RECORDED (row B186) |
| Registration by text in the landing commit | ALREADY RECORDED (`c265d3c`) |
| B161's line, its registration, mutants L1 to L3 | NEW |
| Changes a ruling | none |

**Not searched:** the owner's ruling files, VM101, SER8, the private repository, the lead's, Codex and Gemini inboxes.

## Why the gate was red

The gate reads three files: `window_optimizer.py`, `window_optimizer_bayesian.py` and `window_optimizer_integration_final.py`. B161 changes only the second, by one added line, at `:1539` with the package applied, in `describe_published_generation`:

```
+            "run_id": sc["run_id"],     # [B161] the run that published this generation
```

The gate rebuilds the expected text from `549b73a` plus the registered changes. This line was in neither, and it is not inside a screen-guarded block.

## What was registered

All in `tests/test_discovery_boundary.py`, line numbers with this package applied.

| Where | What |
|---|---|
| `:1861` `_B161_LINES` | B161's line and the line on each side of it, as exact text |
| `:1868` `_strip_b161` | Takes the line out before the comparison. It must be there exactly once, between those two neighbours. Otherwise the gate reds with `NS-text` |
| `:1237-1238` | The gate calls it, for this one file |
| `:1876` `_nonscreen_live`, used at `:1230` | For a mutant credited to `NS-text`, the gate compares the mutated text. Before, it always read the file on disk, so no mutant could test this check |
| `:2290-2297` | Mutants L1, L2, L3 |
| `:113`, and the comment above `_NONSCREEN_HUNKS` | One line of description; the pin offsets leave B161's line out |

**Why by text.** The table's key is a commit: the gate runs `git show <commit>:<file>` and copies lines from it. B161 has no commit yet, and a commit cannot contain its own sha. The text form was used before for this same case.

## What the lead must do

- **Fill in: nothing.** No sha and no placeholder.
- **Land `package_b161_r2.diff` as one commit.** With only the test change, or only B161's line, G-NONSCREEN is red.
- A later sha entry for this file must leave B161's line out of its pin offsets, as the comment in the file says.

## Mutants

| Mutant | Change to `window_optimizer_bayesian.py` | Result |
|---|---|---|
| L1 | one character in B161's line (`run_id` to `run_iD`) | DETECTED, `NS-text` |
| L2 | an extra line directly after it | DETECTED, `NS-text` |
| L3 | an extra line elsewhere in the function | DETECTED, `NS-text` |

**The UNEXPECTED one was Q2e.** It makes a plain run call the screen's entry admission, and must red at `NS-cli-not-called`. That check comes after the text check. With B161 unregistered the text check failed first, so Q2e showed `NS-text`. Now the text check passes and Q2e reds at `NS-cli-not-called`. Its own text and expected word are unchanged.

A wider check, in scratch only (`textcheck.py`):

| Change | Tried | Accepted |
|---|---|---|
| Each character of B161's line removed, doubled or replaced | 264 | 0 |
| An extra line at every place in the file (a new line, or a second copy of B161's) | 5892 | 0 |
| B161's line missing | 1 | 0 |
| The real file | 1 | 1 |

## What was run

Every test command ran through `cap.sh`: `systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0`, `OMP_NUM_THREADS=2`, `CUDA_VISIBLE_DEVICES=''`, started only with 6144 MB available. The lowest at a start was 18965 MB.

The option without the mutant stage is `--only <GATE>`: `main` returns before the mutants. `--mutant <ID> --only <GATE>` runs one mutant; I also set `S95A_MUT=<ID>`, as the file's own runner does.

| Run | Result |
|---|---|
| Round 1 package, `--only G-NONSCREEN` | FAIL `NS-text`, the lead's red |
| Round 1 package, Q2e | FAIL `NS-text`, the lead's UNEXPECTED |
| This package, `--only G-NONSCREEN` | PASS, with its comparison of base and live runs |
| This package, Q2e, W4, L1, L2, L3 | each red at its expected word |
| This package, the other 27 gates, one `--only` run each | 27 PASS |
| All 86 mutants: does the text to replace occur exactly once? | yes, all 86 |
| `r2` on BASE, against round 1 then `r2_only` | the same git tree, `25b9a6e064fd953f9b1b451ff67dcbb225a30530` |

The 27 gates ran three at a time, with the text check beside them, inside one 4 GB scope. Peak of that scope: 911147008 bytes (869 MB).

**Not run:** the whole file; the other 81 mutants; B161's own tests and other suites, because no production file changed in this round.

## This file runs on VM101 only

Its mutant stage was killed at the 4 GB limit on the Kamrui on 2026-12-23 (the lead's measurement, from the brief). Line for every later proof list:

```
tests/test_discovery_boundary.py   # VM101 ONLY, script form, alone; not on the Kamrui (mutant stage killed at 4 GB, 2026-12-23)
```

Command: `python3 -B -u tests/test_discovery_boundary.py`

## Stopped on

Nothing.
