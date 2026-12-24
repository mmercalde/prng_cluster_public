BUILT: yes

## Prior record

- Search scope was `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*.md`, `docs/TB_RULING_REQUEST_*.md`, `docs/PROPOSAL_*.md`, `docs/CHAPTER_*.md`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md` and `docs/exchange`. The command `rg -l --glob '!LEDGER.md' 'B203|Step 2 off versus on|item 41|item 29' <scope> | wc -l` exited 0 and counted 8 matching paths.
- **ALREADY RECORDED.** The first acceptance case is Step 2 off versus on (`docs/TODO_CONSOLIDATED.md:213,498`, `docs/exchange/to_beta/X-ITEM7-PLAN_R1_ALPHA_REVIEW_REQUEST_plan.md:42`, and `docs/exchange/sync/4_ALPHA_NOTE_SEQUENCE_20261129.md:15`). B35 identifies the downstream case in `docs/exchange/to_beta/X-B35-PIN-DEFAULT_R1_ALPHA_REVIEW_REQUEST_step2_pin_by_default.md:154`. B161 R1 and R2 record B203 as a prerequisite for enabling sealed write-back in the requests and reviews at lines 27 and 29, and 7 in each review, respectively.
- **ALREADY RECORDED.** The governing scope is v1.4a section 5, row 41 (`docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:100`). The ll41 implementation is in `inputs_launcher/pkg/package_ll41.diff`. The independent attack records 0 BREAK and 5 GAP findings in `inputs_launcher/attack/ATTACK_l052a.md:143` and identifies the cut at line 170.
- **NEW.** This round removes the case-time probe and adds evidence for the three uncovered behaviors from the attack. See the brief points and replay below.
- The host, SER8 archives, the private repository, external owner logs and cap script, and the earlier comparison and lk41 READY cited by the supplied reports are **NOT CHECKED, outside the clone**. The related exchange ledger was excluded from the search.

Base: `496fa25823fb7f145136ff13d168e01042ddc86a`. The first command, `git rev-parse --short=7 HEAD`, exited 0 and printed `496fa25`. `git apply inputs_launcher/pkg/package_ll41.diff` exited 0 and applied both paths. No hunk needed refitting.

Proof and scratch location is `/tmp/lm41-proof`. Commands, outputs and replay scripts below refer to that folder. Tests ran one file at a time with CUDA, HIP and ROCr devices hidden and a 6 GB address-space cap. The mutation replay used disposable copies for the modified WATCHER, manifest and test files. The P17 replay hit the dataset preflight guard at `tests/test_item41_watcher_step2_argv.py:99–103`.

## Brief points

| Point | Result and location | Evidence |
|---|---|---|
| 1 | Removed the call and evidence entry from the gate case. Restored the local `binding3` in `scripts/diagnostics/e2e_walk_forward.py:2326` inside `run_origin` at line 2115. | `git show HEAD:scripts/diagnostics/e2e_walk_forward.py \| cmp - scripts/diagnostics/e2e_walk_forward.py` exited 0. The whole driver matches base bytes. |
| 2 | Moved the probe and its failure type into `tests/test_item41_watcher_step2_argv.py:20–94`. Both callers on the normal test path use copies of the shipped manifests, prepared at lines 97–108. The probe has no production caller. | `test_main_off` and `test_main_on` at lines 111–119. |
| 3 | Added P3, P10 and P11 coverage at lines 185, 191 and 209. Kept P4 with the fixed Step 3 and Step 5 program names at lines 68–73. An independent expected name catches a change in WATCHER's selection table at `agents/watcher_agent.py:504–512`. | The three named tests in the planted-fault table, the existing parametrized test's `wrong_program` case at line 123, and the W6 replay. |
| 4 | Took on and explicit-off parameters from `agents/walk_forward_gate_apply.py:519–531`, with config materialization stubbed to the temporary path. Test-side expectations are independent. Step 5 gets a synthetic binding because the production completion hook adds its binding later at lines 1250–1254. Kept the bare-off request to check manifest defaults. | `tests/test_item41_watcher_step2_argv.py:50–81,111–119`. Main's existing `tests/test_walk_forward_gate_apply.py:1032–1045` exercises the gate hook with materialization. |
| 5 | Replanted W1–W7, M1–M7 and P1–P17 individually. P18–P23 targeted the deleted case wiring. | `python3 -B /tmp/lm41-proof/replant.py` exited 0 with 31 of 31 caught and 14 passing in its unmutated control. |
| 6 | Scope ends at the argv passed to `Popen` in `agents/watcher_agent.py:3806`; the intercept is in `tests/test_item41_watcher_step2_argv.py:24–36`. | All tests use intercepted child commands. See Limits. |

## Cut table

| Part | Disposition | Reason |
|---|---|---|
| Case-time call and result entry | Out | Eliminates the assertion's ability to stop a counted try. The test exercises WATCHER's dispatch using the shipped manifests. |
| Earlier `binding3` assignment | Out | The original assignment serves the original Step 5 argument construction at base line 2326. |
| Command capture and one argv assertion | Kept in the test file | Covers WATCHER's Step 3 and Step 5 command construction at the child boundary. |
| Step parameters written in the probe | Out for gate settings | The test uses the gate's mapping, with an explicit synthetic binding for Step 5 and a bare-off probe for manifest defaults. |

## Tests

| Run | Exit | Counts |
|---|---:|---|
| ll41 baseline, `/tmp/lm41-proof/baseline.log` | 0 | 10 passed |
| Before the move, P3 applied to the ll41 probe | 1 | 1 failed, `test_no_child_command` |
| Before the move, P10 applied to the ll41 probe | 1 | 1 failed, `test_off_rejects_joined_step5_config` |
| Before the move, P11 applied to the ll41 probe | 1 | 1 failed, `test_on_rejects_repeated_step5_config` |
| Final, `/tmp/lm41-proof/green.log` | 0 | 14 passed, including all three tests above |
| Final replay control | 0 | 14 passed |

The baseline and final command was `python3 -B -m pytest -p no:cacheprovider -q tests/test_item41_watcher_step2_argv.py` with the CPU environment and memory cap above. `python3 -B /tmp/lm41-proof/early_red.py` exited 0 after the three expected pytest exits of 1, recorded in `/tmp/lm41-proof/red.log`. The final control reported four Pydantic deprecation warnings.

## Planted faults

Each row names at least one failing test in `tests/test_item41_watcher_step2_argv.py`. Counts are failed/passed for that individual pytest run. The replay log is `/tmp/lm41-proof/replant.log`. For the P mutations, equivalent replacements target the relocated assertion and its updated comparison logic.

| Fault | Mutation | Witness | Pytest exit | Failed/passed |
|---|---|---|---:|---:|
| W1 | Join option and value | `test_main_on` | 1 | 11/3 |
| W2 | Drop the config key | `test_main_on` | 1 | 13/1 |
| W3 | Keep underscores | `test_main_on` | 1 | 13/1 |
| W4 | Ignore passed parameters | `test_main_on` | 1 | 13/1 |
| W5 | Use the config basename | `test_main_on` | 1 | 11/3 |
| W6 | Select another Step 3 script | `test_main_on` | 1 | 12/2 |
| W7 | Drop the Step 5 binding | `test_main_on` | 1 | 11/3 |
| M1 | Omit Step 3 apply | `test_main_on` | 1 | 13/1 |
| M2 | Omit Step 3 config | `test_main_on` | 1 | 13/1 |
| M3 | Rename Step 3 config | `test_main_on` | 1 | 13/1 |
| M4 | Omit Step 5 config | `test_main_on` | 1 | 11/3 |
| M5 | Omit Step 5 binding | `test_main_on` | 1 | 11/3 |
| M6 | Default Step 3 apply to on | `test_main_off` | 1 | 1/13 |
| M7 | Set a default Step 5 config | `test_main_off` | 1 | 2/12 |
| P1 | Rename diagnostic | `test_on_argv_planted_faults[wrong_option-3---config]` | 1 | 11/3 |
| P2 | Catch the child sentinel as an ordinary exception | `test_main_on` | 1 | 13/1 |
| P3 | Accept no child command | `test_no_child_command` | 1 | 1/13 |
| P4 | Remove the program-name comparison | `test_on_argv_planted_faults[wrong_program-3-None]` | 1 | 1/13 |
| P5 | Skip apply check | `test_on_argv_planted_faults[drop_apply-3---step2-apply]` | 1 | 3/11 |
| P6 | Skip Step 2 config check | `test_on_argv_planted_faults[only_step5_wrong-5---step2-config]` | 1 | 4/10 |
| P7 | Skip binding check | `test_on_argv_planted_faults[drop_binding-5---step3-binding]` | 1 | 1/13 |
| P8 | Skip Step 3 config check | `test_on_argv_planted_faults[old_config-3---config]` | 1 | 3/11 |
| P9 | Accept joined Step 3 on flags | `test_on_argv_planted_faults[joined_apply-3---step2-apply]`, `test_on_argv_planted_faults[joined_config-3---config]` | 1 | 2/12 |
| P10 | Ignore joined flags | `test_off_rejects_joined_step5_config` | 1 | 1/13 |
| P11 | Accept repeated flags | `test_on_rejects_repeated_step5_config` | 1 | 1/13 |
| P12 | Ignore options expected to be absent | `test_on_argv_planted_faults[wrong_option-3---config]` | 1 | 2/12 |
| P13 | Suppress reported problems | `test_on_argv_planted_faults[wrong_option-3---config]` | 1 | 11/3 |
| P14 | Force off mode | `test_main_on` | 1 | 11/3 |
| P15 | Expect the wrong off default | `test_main_off` | 1 | 2/12 |
| P16 | Skip Step 5 comparison | `test_on_argv_planted_faults[drop_binding-5---step3-binding]` | 1 | 4/10 |
| P17 | Re-enable dataset preflight | `test_main_off` | 1 | 13/1 |

## Limits

- GAP-5 stays open as a coverage limit. The assertion ends at the command line, before the shell options and forwarding at `run_step3_full_scoring.sh:357,377,441`, job generation's config read at `generate_step3_scoring_jobs.py:375`, and parsing in the Python Step 5 program at `meta_prediction_optimizer_anti_overfit.py:4953`. L1–L3, J1 and S1 are beyond the assertion. Config materialization and the binding handoff also remain outside the probe.
- The replay ran the focused pytest file, with the boundary at `tests/test_item41_watcher_step2_argv.py:31`. Gate case execution, child programs and the existing gate apply suite were outside these runs.
- `git diff --exit-code HEAD -- scripts/diagnostics/e2e_walk_forward.py agents/watcher_agent.py agents/walk_forward_gate_apply.py agents/walk_forward_gate.py agent_manifests run_step3_full_scoring.sh docs/TODO_CONSOLIDATED.md` exited 0 with zero changes across those paths.

## READY

Hand-landed path is `tests/test_item41_watcher_step2_argv.py` via `package_lm41.diff`. A scratch index populated by `GIT_INDEX_FILE=/tmp/lm41-proof/head.index git read-tree 496fa25` passed `git apply --cached --check --whitespace=error` for the base patch, exit 0. The base patch also passed `git apply --check --whitespace=error` in a clean HEAD extract at `/tmp/lm41-proof/apply.z55yJN`. The round delta passed the same check against a recreated ll41 snapshot at `/tmp/lm41-proof/ll41-tree`. Applying each patch and comparing the resulting payload to the workspace exited 0. The delta also restored the driver byte for byte. The pre-existing clone contract and supplied inputs are outside the patch.

SHA-256 for the landable file and both patches follows. The detached `SHA256SUMS` also records this report's hash and excludes its own self-reference.

- `3822ec89de72109f69e9e0f0df5d5faa43dad08b69a9964f4e22ccd9b9e727c3  tests/test_item41_watcher_step2_argv.py`
- `7d6b8df8cbb2f76b9037d253c287d23241885dec904894c1a52bd3128b658757  docs/drafts/m1_item41_fix2_20261224/package_lm41.diff`
- `39a29972ab0d300b4ecc155f2c77590e9a420e706f92d3cf48f6cbc22b0eada5  docs/drafts/m1_item41_fix2_20261224/delta_since_ll41.diff`
