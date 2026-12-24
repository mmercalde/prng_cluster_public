## Prior record

**Searches run** (this worktree, `7495239`):
- `grep -rnE 'survivor_source|survivors_scored|item 49'` over `docs/PROJECT_FILE_CATALOG.md` (0 lines), `docs/TB_RULING_*` (0; covers the requests), `docs/PROPOSAL_*` (1), `docs/CHAPTER_*` (6), `docs/*_AUDIT.md` (1), `docs/BACKLOG.md` (0), `docs/LEADS.md` (0), `docs/TODO_CONSOLIDATED.md` (2), `docs/exchange/` (8). I read the to-do hits and part of the chapter hits; the others I only counted.
- The same names over all `.py`, `.json`, `.sh`, `.yml` files outside `docs/`; `agent_manifests` and `prediction.json` over all code and tests; file names only under `docs/drafts/`.

| Item | Label |
|---|---|
| The two values, by configuration | ALREADY RECORDED: `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:92` (item 49); to-do row B204 (`docs/TODO_CONSOLIDATED.md:486`); the advisor's ruling as the brief quotes it |
| The same two values, passed by hand in an earlier run plan | ALREADY RECORDED: `docs/drafts/item7_v1/RUNBOOK_STEP0_6_THREE_RUNS_20261203.md:171` (OC-6), `:376` |
| Step 6 stops on the miner's Step 1 files | ALREADY RECORDED (same runbook, `:171`, `:376`); shown again here |
| B202's test turns red on purpose and must be updated | ALREADY RECORDED (row B204) |
| The loop workspace maker refuses its own fragment after the change | NEW |
| A hand run that sets only `intersection` is refused after the change | NEW |
| The loop's applied-values record drops one line | NEW |

CHANGES A RULING: none found.
**Not searched:** VM101, SER8, the rigs, the private repository, `logs/` (owner rulings), project files outside the repository.

Base: 74952394c6bab7cb41b2b538484d4bd4f6da1906 (checked first, equal to the brief).
base 7495239, main c7f34e3 (local ref, read at the end). `git diff --stat` between them is empty for `agent_manifests/`, `agents/`, `prediction_generator.py`, `scripts/make_loop_workspace.py`, the B35 test, the item 6 fragments and the to-do list.
STOPPED-MEMORY: none. Inputs: `sha256sum -c --quiet SHA256SUMS_lead` passed.
Proof folder: none. Scratch folder: one `/tmp/s745a.*` folder on the Kamrui, removed at the end.

# Item 49: the two values in the Step 6 manifest

**The two values do the job on the pipeline route. They should land together with two small companion hunks:** one updates a test that is red on purpose, the other keeps the loop workspace maker working.

| File | What it is |
|---|---|
| `item49.diff` | the change: exactly two lines of `agent_manifests/prediction.json` (`:189-190`) |
| `hunk_b35_test.diff` | B202's test expects these two values and nothing else |
| `hunk_loop_workspace_fragment.diff` | the fragment carries the two values instead of null |

```
"survivor_source": "scored",
"survivors_scored": "survivors_with_scores.json"
```

No version or changelog entry is included. I found no rule that asks for one, and the last two commits that added keys to this file (`3216bc4`, `62b3ad7`) left `version` at 1.5.0.

## How the values reach Step 6

- WATCHER starts from the manifest's `default_params`; a caller's value replaces a default only if the manifest declares the key (`agents/watcher_agent.py:2626` on). An underscore becomes a hyphen (`:3086`); null or empty is left out (`:3102`).
- The loop passes its own two values: `scored` and the checkpoint's scored file (`agents/watcher_loop.py:1592`).
- Step 3 writes `survivors_with_scores.json` (`run_step3_full_scoring.sh:1156`), in the folder WATCHER runs in. Step 5 trains on the same name (`agent_manifests/reinforcement.json:183`).
- With `scored`, Step 6 needs `--survivors-scored` and `--lottery-history` (`prediction_generator.py:1903`, `:1955`). The manifest already gives the history.
- Step 6 also needs the model's sidecar to match: the scored file's sha256 and row count, or the row count alone for older models; the same Step 2 identity; and model labels that end no later than the history (`:1482-1616`).
- The forward and reverse files are still named on the command line but are not read (`:1985`). WATCHER still requires `forward_survivors.json` to exist; the miner route writes it as a summary (`window_optimizer_integration_final.py:4594`).

## What was shown, with made-up files

Commands were built by the real `run_step` and not launched. `prediction_generator.py` then ran in a temporary folder on 60 made-up rows with a hand-written one-split model; nothing was trained.

| Case | Before | After |
|---|---|---|
| Pipeline route, command | no source named | ends in `--survivor-source scored --survivors-scored survivors_with_scores.json` |
| Pipeline route, Step 6 on the miner's summary files | exit 1, `invalid literal for int() ... 'survivor_count'`, no pool | exit 0, 20 votes written |
| Loop route, command | | the same, token for token |
| By hand: another scored file | | the hand value is used |
| By hand: `survivor_source=intersection` only | runs `intersection` | **exit 2, refused**: the manifest's scored file is still passed |
| By hand: `intersection` and `survivors_scored` null or empty | | the same command as before |
| Scored file missing, WATCHER | blocked: `HARD: Primary input missing` | the same |
| Scored file missing, Step 6 itself | not reached | exit 1, `STEP 6 REFUSED: [Errno 2] No such file or directory: 'survivors_with_scores.json'` |
| Model trained on another scored file | not reached | exit 1, `STEP 6 REFUSED ... different generations` |
| Model labels end after the history | not reached | exit 1, `STEP 6 REFUSED ... may have seen the target` |

Scripts and outputs: `demo_*.py`, `demo_*_output.txt`, `argv_base.json.txt`, `argv_new.json.txt`.

## Who else reads the two values

| Reader | What changes |
|---|---|
| `scripts/make_loop_workspace.py:172-184` | **Breaks without the fragment hunk.** `create --manifest-fragments docs/drafts/item6_v1/manifest_fragments` refuses, because the fragment says null and the manifest does not. With the hunk it is accepted |
| `agents/watcher_dispatch.py:358` (`dispatch_learning_loop`) | Also gets `scored`: it calls `run_step` with no parameters |
| `agents/watcher_applied_record.py:637-643` | On the loop route the row for `survivor_source` is no longer written, because the value equals the default. `survivors_scored` is still listed. The seal still records the source |
| `agents/watcher_applied_types.py:145-146` | Nothing: both keys are already allowed |
| `agents/registry/parameter_registry.py` | Nothing: neither key is listed |
| `pool_contract.py:234` (settings hash) | Nothing for the loop. The pipeline route seals nothing (`seal_pool_ledger` is null) |
| `prediction_generator.py:1753` (sealed settings) | Nothing: the loop already seals `scored` |
| `observation_console/` | Nothing: it reads the model sidecar's own `survivor_source` record, not the manifest |
| `scripts/diagnostics/switch_check.py` | Reads every manifest default, so its report shows the new values; not run |

## Tests on the changed tree

One file at a time, on the Kamrui, in `git archive` trees. Files that read old commits had `GIT_DIR` set to this worktree's git folder; the calls I found in them only read.

| Test file | Result |
|---|---|
| `test_b35_step2_pin_default.py` | **1 failed, 86 passed**; base 87 passed; with `hunk_b35_test.diff` 87 passed |
| `test_registry_ll_register.py` | 8 of 9; the same failure on base, about `reinforcement.json`, listed in `scripts/proof_main_reds.json`. It reads the committed manifest, so it did not see this change |
| `test_b35_attack_s566a.py` | 28 passed |
| `test_watcher_loop_lane_a.py` | 30 passed |
| `test_watcher_applied_record.py` | 44 passed |
| `test_walk_forward_gate_loop_hook.py` | 17 passed, in two parts (a first run hit my 55 s limit) |
| `test_watcher_b109_loopback.py` | 219 passed |
| `test_watcher_dispatch_nollm_notify.py`, `test_why_report_flags.py`, `test_watcher_retries_zero_r18.py`, `test_watcher_fixes_r14_r15_r17_b21.py` | 35, 32, 32, 33 passed |
| `test_registry_diaglevel.py`, `test_watcher_safety_repairs.py`, `test_watcher_followup_repairs.py` | exit 0 (script form) |

**Owed on VM101:**
- `tests/test_loop_entry_replay.py` and `tests/test_loop_wiring.py`: they make git clones, which this brief forbids. Both build workspaces with the fragment, so I expect them red without the fragment hunk. Not measured.
- `tests/test_why_report_runner.py`: it runs Step 5 training.
- `tests/test_step2_recheck_inputs_s109f.py`: it names the real run folder `/home/michael/run06r1b_20261205`.
- `tests/test_switch_check.py` and `tests/test_registry_repair.py`: they name the main tree.
- `tests/test_grading_link.py`, `tests/test_ll6_inference_bundle.py`, `tests/test_item4_step2_reach.py`: excluded by the brief.
- The rest of `docs/PROOF_CORE_LIST.md`.

## Stated limits

- No real pipeline step ran. The pool above comes from made-up rows and says nothing about hit rate.
- A hand run that wants `intersection` must pass both keys.
- If Step 6 starts alone with a model and a scored file from different runs, it now refuses.
- On the refusals before the model loads (scored file missing or not matching), Step 6 exits 1 and leaves an earlier `predictions/next_draw_prediction.json` in place (`prediction_generator.py:1990-1993`, `:2049-2052`). Read in the code, not run; it was there before this change.
- If the prediction file is newer than its inputs, WATCHER skips Step 6 as before, so the new values first act after a new Step 3 or 5, or with `--force-step`.
- B161's sealed write-back still needs row B203.

## Landing, by the owner's hand

`scripts/owner_land.py:87` refuses `agent_manifests/`. All the files go in one hand commit, so main is never red or half changed. Only Michael runs this, on VM101, after the attack and the proof, with no WATCHER run going. The lead first puts this folder there and makes the to-do edit (`todo_row_s745a.txt`).

```
cd /home/michael/distributed_prng_analysis
D=docs/drafts/m1_item49_s745a
(cd $D && sha256sum -c --quiet SHA256SUMS)
git diff --stat 7495239 HEAD -- agent_manifests/prediction.json tests/test_b35_step2_pin_default.py docs/drafts/item6_v1/manifest_fragments/prediction.default_params.json
```

The last line must print nothing. Then:

```
git apply --check $D/item49.diff $D/hunk_b35_test.diff $D/hunk_loop_workspace_fragment.diff
git apply $D/item49.diff $D/hunk_b35_test.diff $D/hunk_loop_workspace_fragment.diff
sha256sum -c $D/after_sha256.txt
python3 scripts/todo_landing_check.py
git add agent_manifests/prediction.json tests/test_b35_step2_pin_default.py docs/TODO_CONSOLIDATED.md $D
git add -f docs/drafts/item6_v1/manifest_fragments/prediction.default_params.json
git status --short
git commit -m "B204 (M1 item 49): Step 6 reads Step 3's scored rows on WATCHER's pipeline route, two manifest values, hand-landed"
git push origin main
git push public main
```
