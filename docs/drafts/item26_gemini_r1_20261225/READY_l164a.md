BUILT: yes

## Prior record

Searches, in this worktree at `63c72d7`:
- `git grep -lniE 'e2e_vote_harness.*(seal-from|allow-gpu)|vote-allow-gpu|E2E-V6|generate_full_scoring_jobs'` over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING*` (covers the ruling requests), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange`, `docs/drafts`; I looked at the first 20 file names.
- `git grep -niE 'item 26\b|B225|item 59\b'` in the to-do list, backlog and leads.
- `git grep -lniE 'half.new|put back|PROMOTING|retrain_swap|retrain_check'` over the same documents without `docs/drafts`; I looked at the first 10 file names.

I read hits as lines or file names, not the documents around them. Read whole: `ATTACK_l162a.md`, `READY_l160a.md`.

| Item | Status |
|---|---|
| BREAK 1 to 4, GAP 1 to 5, NIT 1 to 3 | ALREADY RECORDED: `ATTACK_l162a.md` |
| A neural net votes only on the GPU; the package did not ask for it | the rule is ALREADY RECORDED (`docs/drafts/e2e_v1/READY_H6_VOTE_HARNESS_20261123.md:512`, E2E-V6; `scripts/diagnostics/e2e_walk_forward.py:769`); that the package broke it is NEW |
| The recipe listed a job generator that Step 3 does not run | NEW |
| The vote's config file is not in git and was skipped without a word when missing | NEW |
| Ruling changed | none |

Not searched: `logs/` with the ruling files, git history, other machines, the private repository.

Base: `63c72d7dc130d791a54974583f5d7ef58e6820c1`. Input sums: no fault.
Proof and scratch folders: none kept.

**What TFM can do now that it could not before:** the vote harness takes the command, so a retrain can reach a verdict and go live by itself. A failed going-live leaves the old model in place or is finished at the next look, and he is told which.

Nothing here measures hit rate. TFM is judged only by whether its pools hit more often than k/1000 on draws the sieve never saw.

## The points

| Point | Result |
|---|---|
| 1. BREAK 1 | `--history` with the clone's two files (`agents/retrain_check.py:383`). One test runs the real harness on the CPU (`tests/test_retrain_histories.py:1823`). The table below found two more faults of this class; both are fixed |
| 2. BREAK 2 | New and old files are copied beside their places and compared, after a look at the free space, before `PROMOTING` is written (`:115`). After that there are only renames, the record last (`:141`). The old bytes stay as `.<name>.before` until `PROMOTED`. A failed rename puts the old files back (`:151`). "The live model stays" is said only when the old files stand there |
| 3. BREAK 3 | `PROMOTING` keeps the old sums. If a live file is neither old nor from this retrain, the newer files stay, the promotion is closed and he is told once (`:167`) |
| 4. BREAK 4 | `holdout_quality.py`, `subprocess_trial_coordinator.py`, `scripts_coordinator.py` and `utils/step3_results.py` are in. `generate_full_scoring_jobs.py` is out: Step 3 runs `generate_step3_scoring_jobs.py` (`run_step3_full_scoring.sh:432`), now in. A test compares the list with that script |
| 5. GAP 2 | The question asked before the start is asked again right before `PROMOTING` (`:553`) |
| 5. GAP 4 | The last error line of the failed step stands in the reason; without one, its last line (`agents/watcher_dispatch.py:809`) |
| 5. NIT 1, 2 | The limits are checked before the first training, in plain words (`agents/retrain_swap.py:296`) |
| 5. NIT 3 | `STEP6` is written when Step 6's process is there; otherwise the next look starts it again (`:260`) |
| 6. GAP 1 | All eight faults are red when planted, green without |

**Three things for the reader to look at**
1. **Beyond the letter of point 3:** if the live record changes while the retrain is still training, the newer model stays too (`:549`). Without these lines an older model could still replace a newer one without any kill.
2. If his answer file cannot be read right before `PROMOTING`, the retrain does not go live and the training is lost. It is the same question as before the start.
3. The journal has two new lines, `COPIES` (which copies to remove) and `REFUSED` (closed). There is no new file.

## Every argument against the real programs

By reading, unless "run" is said.

| Program, argument | Its rule | Met |
|---|---|---|
| Clone: `create --source --workspace --shared` | source is a git checkout; neither folder inside the other; target and `.partial` not there | yes |
| Clone: node check | must resolve to local nodes only | yes; its default is `localhost` |
| Harness: `--survivors` | list of rows with whole-number seed and features | yes, run |
| Harness: `--dataset`, `--seal-from` | rows with date, session, draw; seal inside the file | yes, run |
| Harness: `--history` | required with a seal; exactly the draws before it | **was no**, now yes, run |
| Harness: `--data-cutoff-index`, `--block-start`, `--block-end` | cutoff not above the block start; block not empty, not past the file | yes, run |
| Harness: `--config` | the file must exist | **was not looked at**; now before any training |
| Harness: `--models-dir`, both `--expect-...` sums | the loaded files have these sums | yes, run |
| Harness: `--k`, `--pool-size`, `--emit-value-ordering full_vote` | a ranking must exist | yes, run |
| Harness: `--out-dir` | must not exist | yes, run |
| Harness: GPU | hidden without `--allow-gpu`; a neural net then cannot be loaded where CuPy is installed | **was no** for a neural net, now yes; run on the CPU only |
| Step 3: `--survivors`, `--config` | default names are preloaded; the pin fits both | yes, copied into the clone and compared |
| Step 3: `--train-history`, `--holdout-history`, `--step2-apply on` | files exist; with `on` they may have any path | yes |
| Step 3: `--chunk-size` | whole number | yes, 1000 |
| Step 3: other manifest settings | unknown options are ignored | yes |
| Step 5: `--survivors`, `--step2-apply on`, pin, Step 3 binding | every row carries the pin; the binding lies beside the rows | yes |
| Step 5: `--lottery-data`, `--holdout-history` | exist; the holdout is not empty | yes; needs item 54's manifest key |
| Step 5: `--persistent-workers` | refused if given | yes, `false` gives no flag |
| Step 5: output | `checkpoint_path` relative, as `_bundle` asks | yes with the shipped `output_dir` |

## Files left out of the recipe

- `agents/retrain_swap.py`: computes the recipe.
- `training_diagnostics.py`, `utils/training_input.py`, `models/gpu_memory.py`: write reports and records.
- `training_health_check.py`: read only when a skip list exists; the clone starts without one.
- `prediction_generator.py`, `integration/metadata_writer.py`, `models/inference_bundle.py`, `models/model_factory.py`, `models/feature_schema.py`: Step 6 and reading a finished model.
- `execution_set.py`, `step23_endpoints.py`: which machine does the work, not what it computes.
- `generate_scorer_jobs.py`: Step 2's ranges; the chosen values are in the pin.
- `utils/prng_encoding.py`: number to name of a generator, taken from `prng_registry.py`, which is listed.
- `utils/__init__.py`, `pool_contract.py`: no part in the fit.
- `adaptive_thresholds.py`, `hybrid_strategy.py`, `sieve_gpu_worker.py` and the five files in `miner/`: the sieve and the dataset pointer; the survivors file is in the recipe by its sum.

## Tests

One process at a time, two threads, no training. Highest memory 550 MB.

| File | On `63c72d7` | On item 54 |
|---|---|---|
| `test_retrain_histories.py` | 198 passed | 198 passed |
| `test_retrain_swap.py` | 61 passed, 1 failed | 61 passed, 1 failed |
| `test_watcher_trigger_approval.py` | 244 passed | 244 passed |
| `test_why_report_flags.py` | 32 passed | 32 passed |
| `test_attack_s467a_b143_b144.py` | 26 passed | 26 passed |
| `test_watcher_safety_repairs.py` (script) | 21 of 21 | 21 of 21 |

- The one failure is the known one, `test_step6_loads_cpu_fixture[None]`: no NVIDIA driver on this machine. With CuPy kept out it passes.
- Planted faults: f03, f04, f05, f06, f09, f10, f12, f15 and twelve in the new lines, one at a time in a private copy. All red; the control is green.
- On item 54 the two files that read git history first failed in my copy, which had neither the history nor `docs/`. With both they pass.

**Fixed paths:** no file names `/home/michael/distributed_prng_analysis`. Pointer, ledger and `daily3` names lie in pytest's temporary folder (`test_retrain_histories.py:29`, `test_watcher_trigger_approval.py:22`). The safety script works in its own `mkdtemp` folder (`:160`). None makes a repository or worktree.

**The diffs:** `package_l164a.diff` on `63c72d7`, and `delta_since_l160a.diff` on l160a, give this tree byte for byte. This base does not hold item 54. l160a did not go onto item 54 with plain `git apply`; I moved one block in `tests/test_why_report_flags.py`, unchanged, and this package does.

## Limits

1. GAP 3: also with the switches off, Step 5 writes `retrain_recipe` into the model's record, or prints a line if it cannot.
2. GAP 5: his No without a draw is dated in UTC, so a No on December 24, 5 PM in California also stops both draws of December 25.
3. The live folder can still be mixed in two cases: after a kill, until the next look; and while the disk refuses both the replacing and the putting back. Step 6 refuses it then. In the second case he is told; after a kill, only if the next look cannot finish it.
4. If Step 6 cannot start after a retrain went live, WATCHER tries it again at every look.
5. Not run: the real clone program (it calls `git clone`), real Steps 3, 5 and 6, and a neural net vote on a real GPU.
6. By reading: the rigs run their own copies of the Step 3 worker. The recipe holds VM101's copy, so a rig with an old copy is not seen.
7. NIT 4 of the attack (two decision lines go with the clone) was not in my order and is unchanged.
8. Limits 2, 3 and 4 of READY_l160a still hold.

## Switching on: what is now true

The steps of READY_l160a stand. What changed:
- Item 54 first, then this package. `agents/watcher_agent.py` is landed by hand, as before.
- Then a live model with a recipe (way A or B there), **after** both landings. Without it the first retrain is refused.
- `reinforcement_engine_config.json` must be in the live folder. It is not in git; I did not look at the live folder.
- "Without step 2 nothing breaks, but no retrain goes live" is now true for the reason it gives. Before, none could go live with step 2 either.
- The first retrain is the first run of the real clone program and real Steps 3 and 5 together with this check.

Next: one short Claude read of the delta, then Gemini, then the owner's landing.
