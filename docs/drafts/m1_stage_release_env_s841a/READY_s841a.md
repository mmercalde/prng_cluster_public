BUILT: yes

# READY s841a: importing the stage tool no longer takes the card away from the steps

Base: e08f9ba644ac26539ce91c08cf7dad38e92a5394, with item 6 (`package_i6_land.diff`) applied first.
Package: `package_s841a.diff`. It changes `scripts/stage_release.py` (one line moved, one comment) and
`tests/test_stage_release_k3.py` (gates KE8 and KE9).
Proof and scratch folders: none left; the one temporary folder under `/tmp` was removed.

## Prior record

Searches (this worktree at `e08f9ba`):
- `grep -n "stage_release\|CUDA_VISIBLE"` over `docs/TODO_CONSOLIDATED.md`, `BACKLOG.md`, `LEADS.md`, `PROJECT_FILE_CATALOG.md`
- `grep -rlE "stage_release.*CUDA|CUDA.*stage_release" docs`: no hit
- `grep -lE stage_release` over `docs/TB_RULING_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md` (no hit) and `grep -rl` over `docs/exchange` (hits by name only; not read further)
- `grep -rn CUDA_VISIBLE docs/drafts/m1_item54*`; `grep -rnE "KX0.*(key_grade_lines|CRASH|crash|red)" docs`
- code: every write to `os.environ` in `*.py`, and every file that names `stage_release`

| Item | Label |
|---|---|
| Importing `scripts/stage_release.py` hides the card from the importer's children | NEW in the documents searched; the fault itself was given in the brief |
| The practice tool as part of WATCHER's loop | ALREADY RECORDED: `docs/TODO_CONSOLIDATED.md:564`, row B234 |
| Control KX0 of `test_stage_release_k3.py` crashes | ALREADY RECORDED: `docs/drafts/b179_gemini_r1_20261223/READY_B179.md:92` |
| `CUDA_VISIBLE_DEVICES` does not hide the card from OpenCL (LightGBM) | ALREADY RECORDED: `docs/TODO_CONSOLIDATED.md:263` |

Nothing here CHANGES A RULING. Not searched: `logs/` (git-ignored), VM101, SER8, the private repository, project
files outside the repository. The 10:16 AM run was not looked at; its facts are the brief's.

## What changed

`os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")` moved into the existing `if __name__ == "__main__":`
block, after the REAL_DISABLED refusal and before the first project import. An import now changes nothing.

It reached a step by two ways; both are closed by the one line:
1. approval: `agents/watcher_agent.py:5685` imports the practice runner, which imports the stage tool; the step
   then gets a copy of WATCHER's environment (`:3927`).
2. the practice run: the runner had already emptied its own setting at import, then handed it to its learner
   (`scripts/practice/run_practice_loop.py`, `launch_learner`).

**Correction to the brief:** both uses in `agents/watcher_loop.py` are practice only at this base. `:1444` is under
`if "practice" in self.ws.marker`, and the function around `:413` returns before the import when there is no
practice request. I found no path by which the loop on real draws met this fault. It is closed there for a later caller too.

## Point 2: who leans on the line

| Importer | After the change |
|---|---|
| `daily3_scraper.py` (`read_authority`, `real_stager`) | Loads nothing that opens the card and starts no child. |
| `scripts/outcome_known_backfill.py:22` | Takes two names from it; loads nothing that opens the card and starts no child. |
| `agents/watcher_loop.py`, `practice_pregrade` | Only reads release lines; opens no card and starts no child itself. |
| `agents/watcher_loop.py:1444`, `start` | Only checks pointers here; the steps and the Chapter 13 child that follow now get the caller's setting. For the steps that is the aim; Chapter 13 gets what it already gets on real draws. |
| `scripts/practice/run_practice_loop.py:22` | Its learner now gets the caller's setting, which is the aim. |
| `scripts/make_loop_workspace.py` (used by the runner, does not import the tool) | Its resolver child sets the empty value itself. |
| Test files that import it | They no longer get the card hidden by the import. The ones run here stay green; the rest are in the proof list. |

No importer has to set it for itself.

## Point 3: modules that change the environment at import

Measured in a fresh `python3` per module, setting not set / empty / `0`, before and after the change.

| Entry | Old line | New line |
|---|---|---|
| `scripts.stage_release` | not set becomes empty | no change |
| `scripts.practice.run_practice_loop` | not set becomes empty | no change |
| `scripts.outcome_known_backfill` | not set becomes empty | no change |
| `agents.watcher_agent`, `agents.watcher_loop`, `chapter_13_orchestrator`, `daily3_scraper` | no change at import (the last three name the tool only inside functions or further down) | no change |

With empty or `0` nothing changed, old or new. Imports inside functions: I read them, followed them through the
repository (162 modules reachable) and measured the 69 that the entries and the workspace builder name directly.

| Other module | Changes at import | Does a step get it | Card setting |
|---|---|---|---|
| `prediction_generator` (through `survivor_scorer.py:29-31`) | `ROCM_PATH`, `HIP_PATH`, `CUPY_CUDA_MEMORY_POOL_TYPE=none`, only if not set; on hosts named `rig-6600*` also `HSA_*` and `PYTORCH_HIP_ALLOC_CONF` | yes, once the loop has asked it for the pool size (`watcher_loop.py:912`) | no |
| `window_optimizer` | `KMP_DUPLICATE_LIB_OK`, `KMP_INIT_AT_FORK`; no line of ours, so a library it loads | yes, after WATCHER reads the search bounds (`watcher_agent.py:886`) | no |
| `window_optimizer_integration_final`, `sieve_filter`, `sieve_gpu_worker` | `PATH`, `LD_LIBRARY_PATH`, `CPATH`, `ROCM_PATH`, `HIP_PATH` | reachable only inside functions further down; I found no WATCHER call that does it, by reading only | no |

Other modules with the same fault: **0**. No other file was changed. `CUPY_CUDA_MEMORY_POOL_TYPE` can reach later
steps; it does not choose or hide a card, so it was left alone.

## Point 4: the test

- **KE8.** WATCHER's own `main()` takes `--approve-loop` in a made-up practice workspace, imports the runner itself,
  and its real step starter (`_run_step_streaming`) starts a small program that writes down its setting. Not set stays not set,
  `0` stays `0`, empty stays empty. Stand-ins: loading and checking the workspace, the stop check, WATCHER's
  constructor and progress file, and the loop's approval entry, which here only starts the one step.
- **KE9.** The tool run as a program: a made-up first project module already sees the card hidden.
- **Old line put back:** KE8 is red, `WATCHER was started with not set, the step got ''`. KE9 stays green, as it should: it
  guards what must not change.

## Point 5: test runs (Kamrui, one at a time)

| File | Result with the change |
|---|---|
| `test_stage_release_k3.py` (script) | 15 of 15 gates; control KX0 crashes, the same with the old line |
| `test_stage_release_u3.py` | 305 passed |
| `test_practice_loop_item54.py` | 46 passed (46 with the old line) |
| `test_item54_inputs.py` | 67 passed (67 with the old line) |
| `test_scraper_u4.py` | 161 passed |
| `test_watcher_loop_lane_a.py` (script) | 30 passed (30 with the old line) |
| `test_b140_loop_staged_name.py` | 35 passed |
| `test_k4_outcome_known_backfill.py` | 98 passed |
| `test_outcome_known_k125.py` (script) | 11 passed |

768 of 769. The one red is KX0: it loads an old `pool_contract` (`2eb65de`) that has no `key_grade_lines`.
Highest memory of one process: 0.56 GB. No process was killed.

How the trees were made: `git archive HEAD` plus the diffs in a temporary folder. Several tests ask git for the file
list, the head and old versions. So each of the two trees got a `git init`, a forced `git add`, its HEAD file set to the
base sha, and read access to this repository's objects. No commit was made. Before that was complete, these files
were red for that reason alone: `test_item54_inputs.py`, `test_practice_loop_item54.py`, and one gate of lane A.

Path check: every dataset, pointer and ledger path hit is a made-up temporary folder; two
`/home/michael` hits in lane A are comments. **Order slip:** the first run of `test_stage_release_k3.py` came before this
check; the check then found nothing against it.

## Applying it

| Tree | Result |
|---|---|
| `e08f9ba` + item 6 | applies |
| `e08f9ba` + item 6 + item 18 + item 16 | applies; `test_stage_release_k3.py` 15 of 15 there |
| `e08f9ba` without item 6 | **does not apply as it is**: item 6 changed a line of its context. With `git apply -C2` it does, and the 15 gates pass |

## What TFM can do now that it could not

A retrain approved in a practice workspace, and the practice run itself, start their steps with the card setting that
WATCHER or the runner was started with. Before, a setting that was not set reached every step as "no card".

## Limits

- No real step, training or GPU job was run. That the three model families and CatBoost now use the card on VM101 is
  expected, not shown; the next practice run shows it.
- A WATCHER or runner started with the card hidden still hands that on. That is the caller's choice.
- Run as a program, the tool hides the card only when the setting is not set; a `0` stays `0`, as before.
- The one-line mutants of `test_stage_release_k3.py` were not run.

## For the landing proof

Tests that read or name a changed file:
`tests/test_stage_release_k3.py`, `test_stage_release_u3.py`, `test_scraper_u4.py`, `test_practice_loop_item54.py`,
`test_item54_inputs.py`, `test_k4_outcome_known_backfill.py`, `test_lost_receipt_b193.py`, `test_seal_damaged_b133.py`,
`test_b179_no_final_before_target.py`, `test_b183_reader_survey.py`, `test_b189_attack_s529a.py`,
`test_b189_stream_id_newline.py`, `test_k3_lineage_ascii_digits.py`, `test_k3_lineage_ascii_digits_s485a.py`,
`test_release_status.py`, `test_staged_label_attack_s526a.py`, `test_u1_attack_s476a.py`,
`test_walk_forward_gate_core.py`, `test_attack_s474a.py`, `test_attack_s490a.py`, `test_attack_s495a.py`,
`test_attack_s503a.py`, `test_attack_s514a.py`, `test_attack_s519a.py`, `tests/attack_s439a/test_attack_s439a.py`,
`tests/attack_s445a/test_attack_s445a.py`, `tests/attack_s450a/test_attack_s450a.py`; and two that this job was not allowed to
run or open: `test_dataset_release.py`, `test_practice_streams.py`. Then `docs/PROOF_CORE_LIST.md`.
