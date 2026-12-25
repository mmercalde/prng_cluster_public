BUILT: yes
## Prior record

| Package lines against HEAD | lo54 before | lr54 after |
|---|---:|---:|
| Programs, additions / removals | 1,258 / 65 | 1,213 / 72 |
| Tests, additions / removals | 2,139 / 12 | 2,329 / 12 |

Counts use `git apply --numstat inputs_launcher/pkg/package_lo54.diff` and `git diff --cached --numstat HEAD` in the isolated patch index. Both exited 0. Program changes grew the base by 1,141 lines, down from 1,193. Test changes grew the base by 2,317 lines, up from 2,127. The runner itself went from 732 to 673 lines.

Base: `7fae29648eab5f11c42344920dd681589cc55c6a`. First command `git rev-parse --short=7 HEAD` exited 0 and printed `7fae296`. The next command, `git apply inputs_launcher/pkg/package_lo54.diff`, exited 0. The prior builder's results are at `inputs_launcher/pkg/READY_lo54.md`. The deletion inventory is at `inputs_launcher/attack/ITEM54_REUSE.md:35`, the stop finding at `inputs_launcher/attack/READ_l135a.md:65`, and the Step 3 and setup findings at `inputs_launcher/attack/REFUSALS.md:8`.

NOT CHECKED, outside the clone. The earlier builders' scratch logs and proof scripts, the host configurations and keys, the production files, and the earlier packages named by the prior report that are absent here. Scratch for this build is `/tmp/lr54` and pytest's per-test folders in `/tmp/pytest-of-michael`.

## Refit

| Input | Old lines → applied lines |
|---|---|
| `inputs_launcher/pkg/package_lo54.diff` | No text refits. All 15 package paths applied via Git. The additional `step23_endpoints.py` change is in the delta. |

## First practice run

These are the operator commands from `inputs_launcher/attack/PRACTICE_RUN_PAGE.md:10`, adjusted for setup's history and pin import. Start with a local checkout containing the applied package. Run the commands on the intended learning machine with its usual Step 1–6 environment. The initial Step 2 and Step 3 commands still use the configured fleet. The approval takes its node set from the practice workspace. The command flags were checked in `window_optimizer.py:2049`, `miner/range_miner_worker.py:3300`, `run_scorer_meta_optimizer.sh:36`, `run_step3_full_scoring.sh:343` and `meta_prediction_optimizer_anti_overfit.py:4827`. The owner commands below were not run in this build.

```bash
set -euo pipefail
B=/tmp/practice-lr54-first
L="$B/learn"
W="$B/ws"
P="$B/private"
# Set SOURCE to an absolute path to the local checkout containing item 54.
: "${SOURCE:?Set SOURCE}"
mkdir -m 0700 "$B"
git clone --no-hardlinks "$SOURCE" "$L"
# If the package is uncommitted in SOURCE, apply it in L as well.
# git -C "$L" apply "$SOURCE/docs/drafts/m1_item54_last_20261224/package_lr54.diff"

printf '%s\n' '{"name":"lr54_skip3","consumption":{"default":{"pre":3,"post":0,"anomaly":{"prob":0.0,"units":0}}}}' > "$B/spec.json"
cd "$L"
python3 scripts/practice/practice_streams.py --spec "$B/spec.json" \
  --workspace data/practice_lr54/prefix --truth-dir data/practice_lr54/truth --holdout 14
mkdir -m 0700 "$L/st1"
PYTHONPATH=. nohup python3 -u window_optimizer.py --strategy bayesian \
  --lottery-file "$L/data/practice_lr54/prefix/daily3_practice.json" --trials 1 \
  --max-seeds 16777216 --seed-start 0 --prng-type java_lcg --use-range-miner \
  --execution-set-nodes localhost --worker-pool-size 1 --staging-dir "$L/st1" > "$L/step1.out" 2>&1 &
step1_pid=$!
```

When port 5700 is listening, start the local worker in the same shell and wait for Step 1. Use the generated synthetic prefix for all subsequent steps. There is no `--step1-manifest-pin` flag. The Step 1 command passes the prefix by its explicit path.

```bash
ss -ltn | grep :5700
CUDA_VISIBLE_DEVICES=0 CUPY_CACHE_DIR="$B/cupy" PYTHONPATH="$L" \
  nohup python3 "$L/miner/range_miner_worker.py" --host 127.0.0.1 --port 5700 \
  --gpu-id 0 --device-index 0 > "$L/worker.log" 2>&1 < /dev/null &
wait "$step1_pid"

bash run_scorer_meta_optimizer.sh 100 --sample-size 450 --step2-config-mode pin > "$L/step2.out" 2>&1
bash run_step3_full_scoring.sh --survivors bidirectional_survivors_binary.npz \
  --config optimal_scorer_config.json --step2-apply on > "$L/step3.out" 2>&1
python3 meta_prediction_optimizer_anti_overfit.py --survivors survivors_with_scores.json \
  --lottery-data train_history.json --compare-models --trials 20 --k-folds 20 \
  --model-type catboost --output-dir models/reinforcement --enable-diagnostics \
  --diagnostics-level full --step2-apply on --step2-config optimal_scorer_config.json > "$L/step5.out" 2>&1

M=$(python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoint_path"])' \
  "$L/models/reinforcement/best_model.meta.json")
case "$M" in /*) ;; *) M="$L/$M" ;; esac
h() { sha256sum "$1" | cut -c1-64; }
printf '{"prefix_sha256":"%s","scored_sha256":"%s","sidecar_sha256":"%s","model_sha256":"%s"}\n' \
  "$(h "$L/data/practice_lr54/prefix/daily3_practice.json")" "$(h "$L/survivors_with_scores.json")" \
  "$(h "$L/models/reinforcement/best_model.meta.json")" "$(h "$M")" > "$B/proof.json"
S=$(readlink -f "$L/bidirectional_survivors_binary.npz")
if [ "$(stat -c %h "$S")" -gt 1 ]; then
  install -m 0600 "$S" "$L/finished_step1.npz"
  S="$L/finished_step1.npz"
fi
python3 scripts/practice/run_practice_loop.py setup --workspace "$W" --private "$P" \
  --stream-id lr54-skip3 --spec "$B/spec.json" --holdout 14 --checkpoint-proof "$B/proof.json" \
  --scored "$L/survivors_with_scores.json" --sidecar "$L/models/reinforcement/best_model.meta.json" \
  --model "$M" --survivors "$S"
```

For the first run with approval, write the replay fixture before starting the coordinator. For a run without approval, omit the fixture and its argument. The fixture's date is the seventh held-back draw under the default calendar. Run the approval from `$W` using the cycle ID printed by the coordinator.

```bash
printf '%s\n' '{"schema":"tfm.loop.replay_approval_fixture.v1","requests":[{"request_id":"lr54-r1","graded_draw":{"date":"2021-01-31","session":"midday"},"steps":[3,5,6]}]}' > "$B/requests.json"
cd "$W"
run_practice() {
  python3 scripts/practice/run_practice_loop.py run --workspace "$W" --private "$P" \
    --primary-k 20 --loop-replay-approval-fixture "$B/requests.json"
}
run_practice
# Set CYCLE to the cycle ID printed at "waiting for approval".
: "${CYCLE:?Set CYCLE}"
python3 agents/watcher_agent.py --approve-loop "$CYCLE" --request-id lr54-r1
run_practice
```

If the Step 2 outputs are stored elsewhere, install the pair before approving. Both files must come from the pin made for the same survivors bytes. Setup derives the two root histories from the generated prefix when `--survivors` is given. To use the Step 1 history files directly, the existing copy commands are below.

```bash
install -m 0600 "$L/optimal_scorer_config.json" "$L/optimal_scorer_config.pin.json" "$W/"
install -m 0600 "$L/train_history.json" "$L/holdout_history.json" "$W/"
```

A later finished search can seed a fresh workspace with new `$B`, `$W`, `$P` and stream ID. The current practice checkpoint import refuses a second import in a running workspace. See `scripts/make_loop_workspace.py:396` and `agents/watcher_loop.py:1274`.

## Build points

| Point | Result and evidence |
|---|---|
| 1. Remove duplicate work | The generator now supplies the split metadata and writes and validates its own files. The runner keeps the contiguity check used to advance exactly one draw at a time. The runner no longer rereads the K3 release receipt after release, rereads all rows to check K3's prefix, or separately checks the previous release and grade before dispatch. The WATCHER check remains at the point where an existing grade becomes input to learning. The owner/mode checks on the directory hierarchy and its entries were deleted. See `scripts/practice/run_practice_loop.py:135,504,612`, `scripts/practice/practice_streams.py:826`, `agents/watcher_loop.py:392,1865` and `scripts/stage_release.py:592,725`. The synthetic replay, stage-link recovery and STOP mode tests passed. |
| 2. STOP during approved retraining | A STOP after Step 3 is reported before Step 5 and approval records `APPROVAL_FAILED` with `rc: "halt"`. The cycle records `STOPPED step_failed` as main does. After lifting STOP the operator sees the instruction to start a fresh practice workspace. See `agents/watcher_loop.py:2035,2490`, `scripts/practice/run_practice_loop.py:361` and the R2 regression at `tests/test_practice_loop_item54.py:1307`. |
| 3. Approved localhost retrain | WATCHER sends node names for a frozen subset, and Step 3 resolves and checks the same set ID. The whole fleet hands down its original profile and ID without a node list. Reading past F1, I found local-only handling for history verification, dispatch, result collection and the merge. Remote transfers iterate the resolved remote nodes, and the result chooser accepts localhost results. See `agents/watcher_agent.py:3897`, `step23_endpoints.py:125`, `run_step3_full_scoring.sh:329,555,630,850,919,1125,1195`, `scripts_coordinator.py:670,2089` and `utils/step3_results.py:108,159`. The shell test reaches the missing-pin check through the partial handoff and the setup histories with both transport and job dispatch stubbed. The setup pin test verifies that the replacement config and pin load against the installed NPZ. See `tests/test_practice_loop_item54.py:949,1352,1377`. |
| 4. Named finished Step 1 result | Pass the resolved, single-link NPZ path to the existing `--survivors` flag. Setup imports and validates the file and derives default histories using the existing writer. Setup finds the optional Step 2 pair beside the explicitly named scored file. The same paths can be used in a fresh workspace after a later completed search. A running workspace has no route to apply later window settings or install a second set of histories through a new search. See `scripts/make_loop_workspace.py:325,339,396`, `scripts/practice/run_practice_loop.py:223`, `agents/watcher_loop.py:1274,1314` and `tests/test_practice_loop_item54.py:1286`. |
| 5. Ordinary umask STOP | A STOP created under umask 0002 has mode 0664 and returns `PRACTICE_STOP` with no new workspace files. The same assertion covers the configured main halt file. See `scripts/practice/run_practice_loop.py:58,612` and `tests/test_practice_loop_item54.py:1105`. |
| 6. Repeated run | Twelve distinct held draws each had one grade, release and seal, in the same order. The learner was checked against the released pointer before dispatch, and the intake hook checked that the target was still unknown before staging. Chapter 13 graded candidates before release. Four verified SIGKILLs around draw seven covered before stage, after stage, after grade, and after the current pointer move. The approved stand-in Steps 3 and 5 ran between the sixth release and seventh seal. A second exhausted run added no records. See `tests/test_practice_loop_item54.py:132,549`. The ordinary comparison had 51 files per side and zero differences after normalization. Ordinary preflight checks explicitly named files for Steps 3 and 5 when paths are provided. |
| 7. Package and first run | The counts are above the operator commands. The patches were generated from the clean commit and the applied lo54 image, respectively. `python3 /tmp/lr54/check-worktree.py` exited 0, with a plain `git apply --check` and `git apply` for each patch followed by a byte and executable-bit comparison of all 16 paths. |

### Checks that stayed

| Area | Reason |
|---|---|
| Generator copy and private path checks | The generator derives its allowed data root from its own source location. The copy lets setup keep generator outputs and the vault in the private tree before the workspace exists. See `scripts/practice/run_practice_loop.py:112,118` and `scripts/practice/practice_streams.py:737`. |
| Coordinator lock and learner process | The coordinator phase spans WATCHER and K3 calls. WATCHER's claim covers its own calls and K3's lock covers stage and release separately. Removing the coordinator lock while preserving phase serialization, or running the learner in-process with the existing coordinator, needs new code. See `scripts/practice/run_practice_loop.py:91,307,633`, `agents/watcher_loop.py:493` and `scripts/stage_release.py:506,728`. |
| Path/link checks and stage-link recovery | K3 checks its own stream files and refuses two-link version files. The coordinator recovery recognizes the incomplete publication created by a kill in K3's link/unlink window. The runner also handles workspace and private files outside K3's stream guard. See `scripts/practice/run_practice_loop.py:33,58,411`, `scripts/stage_release.py:212,234,383` and `tests/test_practice_loop_item54.py:687,870`. |
| Checkpoint staging and overlay | The importer may open the path recorded in the input sidecar. The runner normalizes it to the explicitly supplied model copy before import. Using the general overlay as-is would copy all untracked, unignored files, including possible source inputs. The existing restricted program overlay includes the amended endpoint resolver. Setup's fsyncs also cover the importer's scored and model copies before marker publication. See `scripts/practice/run_practice_loop.py:176,197,253` and `scripts/make_loop_workspace.py:220,424,449`. |
| Receivers, seal checks and pregrade | Some checks are shared with the ordinary loop, but the coordinator uses them before opening the private vault and when restarting from an on-disk cycle. WATCHER's pregrade check is also used when run directly for an approval. Removing these checks outright would move validation past the action they guard. See `scripts/practice/run_practice_loop.py:271,394,411,504` and `agents/watcher_loop.py:1435,1865,2381,2450`. The approved retrain path remains in the package. |

## Planted faults

`python3 /tmp/lr54/mutate.py` restored the source bytes after each run. Each individual test ran alone.

| Fault | Test selection | Exit and count |
|---|---|---|
| Propagate STOP instead of recording the approved step halt | `approval_records_stop_before` | 1, 1 failed, 45 deselected |
| Omit the partial set names | `step23_resolves_only_frozen` | 1, 1 failed, 45 deselected |
| Omit the default history writes | `named_step1_result_installs_default_histories` | 1, 1 failed, 45 deselected |
| Omit the Step 2 config and pin import | `setup_installs_pin` | 1, 1 failed, 45 deselected |
| Reinstate a mode fault for group-writable entries | `stop_writes_nothing and workspace` | 1, 1 failed, 45 deselected |

## Tests and limits

`bash /tmp/lr54/test` runs one pytest file at a time, with GPU visibility cleared and a 5,859,375 KiB address-space cap per process. The practice setup fixture copies only the required tracked program and configuration files into disposable directories. It substitutes paths and the local hostname and uses synthetic datasets, checkpoints and fixtures. No test hit the memory cap. No forbidden suite, real pipeline, fleet launch or worker was run.

| Command or proof | Exit and counts |
|---|---|
| `bash /tmp/lr54/test tests/test_practice_loop_item54.py -k 'test_setup_with_real_directory_check or records_stop_before or resolves_only_frozen or installs_default_histories or stop_writes_nothing'` on lo54 | 1, 4 failed, 2 passed, 39 deselected. The failures covered STOP mode, STOP during approval, missing histories and the partial set. |
| Same file, `-k installs_pin` before importer change | 1, 1 failed, 45 deselected. The failure is the missing workspace pin. The first fixture attempt needed a synthetic search-space definition because Optuna is absent. |
| Same file, `-k 'installs_pin or installs_default_histories or records_stop_before or resolves_only_frozen or step3_script_history_guard or stop_writes_nothing'` after fixes | 0, 8 passed, 38 deselected. |
| `bash /tmp/lr54/test tests/test_practice_loop_item54.py` after deletion and test updates, before pin import | 0, 45 passed. The 12-draw, four-kill proof ran here. |
| `bash /tmp/lr54/test tests/test_practice_loop_item54.py` on the final files | 0, 46 passed. |
| `bash /tmp/lr54/test tests/test_item54_inputs.py` | 0, 67 passed. |
| `bash /tmp/lr54/test tests/test_b140_loop_staged_name.py` | 0, 35 passed. The message inventory covers the STOP message and the practice grading details that can contain a drawn version's information. |
| `bash /tmp/lr54/test tests/test_why_report_flags.py` | 0, 32 passed. |
| `bash /tmp/lr54/test tests/test_watcher_halt_persistence.py` | 0, 59 passed. |
| `bash /tmp/lr54/test tests/test_attack_s467a_b143_b144.py -k undo` | 0, 1 passed, 25 deselected. |
| `PRACTICE_SELFTEST_DIR=/tmp/lr54/streams python3 tests/test_practice_streams.py --only test_opt_in_no_importer` | 0, 1 of 1 passed. |
| `python3 /tmp/lr54/off.py base` and `python3 /tmp/lr54/off.py built`, then `python3 /tmp/lr54/compare.py` | All exited 0. Three ordinary cycles per side with stand-in children, and 51 files per side. There were zero unmatched or differing files after normalizing run paths, clocks, process IDs and the digests derived from those fields. |
| `python3 /tmp/lr54/preflight.py /tmp/lr54/base` and `python3 /tmp/lr54/preflight.py "$PWD"` | Both exited 0. Base missed two Step 3 input files and one Step 5 input file. The built version found all the explicitly named inputs. |

The replay verifies the real grading and release ordering with stand-in scoring, training and prediction. Real hardware scoring and retraining remain for the owner's first run. The Step 3 result checks require a fresh run directory and valid results even with localhost only. The separate-process runner leaves the vault and generator truth outside the learner workspace. The staged candidate is available to the grader before release, while the learner uses the current pointer. See `run_step3_full_scoring.sh:875,1195` and `scripts/practice/run_practice_loop.py:504`.

## READY

Hand-landed paths: none. Both diff files cover the full set of changed source paths for their respective bases. The detached `SHA256SUMS` also checks this report.

- `agents/watcher_agent.py` · `fa96256738524331f5baa2041967c69e4e10513cf790a130d2b66e2018094ea7`
- `agents/watcher_loop.py` · `a0bbc7762cb80275f3e1a3b2bde718edc1b316eaa66fb805c0a50e3f40c18d3c`
- `preflight_check.py` · `53898f5ec1a96ce0e9855ac1a0dfa04559ab23994ae5aafde3b2ec5ad66e21c0`
- `scripts/make_loop_workspace.py` · `bc0801b25a0c2dcec54c24d7feedcaace64b5dd9d58be1be35280c193eefbe0d`
- `tests/test_attack_s467a_b143_b144.py` · `72e00cad88bc708eb8ce83006228a00701779c8c5b6f3ce2822a1448c0810a8e`
- `tests/test_b140_loop_staged_name.py` · `a4ca331e51f1df7f43e64b8330dd369a49354118a8a3064c6f565786b0e4f740`
- `tests/test_practice_streams.py` · `21dcc17c9ee22bfdc8f15999f5032353b62193616d55684f31507ccfa0a6a8e2`
- `tests/test_watcher_applied_record.py` · `902f2046bfb5219b314e52659c267fbece8836c15fd0d7e4c9ad2579905163c2`
- `tests/test_watcher_b143_b144.py` · `9bf74d17f38fb8ec0f0b8b03021ef3175b14594e65da09ea46854ec0e139c6d0`
- `tests/test_watcher_b143_b144_proposal.py` · `81bbc57b9e08d865ae22fa2a4112d50ac10105bcfbd0e479d7f47f8ee0a7afcc`
- `tests/test_watcher_loop_lane_a.py` · `0746fe0b0c2d21d4b85c73065969f121c697248159d564bda36a56fdf9aa1a8d`
- `tests/test_why_report_flags.py` · `cab4570dbb0fdfee84cfe73f816ae95199df132469e4235dbb5f82a0736e7b75`
- `scripts/practice/run_practice_loop.py` · `bccc9a8b77884db0581f48dcb4a45540871bf1941922e71d8ff35488cb25bfcf`
- `tests/test_item54_inputs.py` · `8365822812181b2e10f427d6d48f514e9e661ba6b697803b0e9e447cf2168872`
- `tests/test_practice_loop_item54.py` · `bb0a7d4953e4680b84713583fe30562878e1e89c14ce3b8bdda582f2b20327f7`
- `step23_endpoints.py` · `2d6a625d498357a2746733739a841e4fe2a4eac09eaaae349fcfc8453f312ea9`
- `docs/drafts/m1_item54_last_20261224/package_lr54.diff` · `c95bbb03f6b411a286fa4fc7b7eaba261326402c0da312c998b8265b5ab3583b`
- `docs/drafts/m1_item54_last_20261224/delta_since_lo54.diff` · `bb428fb927298c2667832097b78ee4c8c852718abb36b0dee9dc89b35277e695`
