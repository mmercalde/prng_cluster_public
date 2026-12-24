BUILT: partly

## Prior record

Base: `4128f4ff68dca2a3605b6c1185b99bd9288fb284`. The first command, `git rev-parse --short=7 HEAD`, exited 0 and printed `4128f4f`. Both prerequisite patches applied with exit 0 and zero hand-refitted paths.

The supplied SER8 logs record Stage 4 at 12/24, exit 1, with two rejected hunks (`inputs_launcher/attack/red_stage4_miner_launch.log:28`) and why-report at 23/24 with 20/21 faults killed, exit 1 (`inputs_launcher/attack/red_why_report_auto.log:47`). The brief records the original item-25-only result as 24/24 Stage 4 and 24/24 with 21/21 faults killed for why-report. Those item-25 baseline counts are prior record.

| Point | Work and evidence |
| --- | --- |
| 1. Recorded launcher | The new stop admission split the first hunk into the directory change and the params insertion. The old second hunk moved down 14 lines and now treats the WATCHER invocation without `--clear-halt` as context. The tail hunk also moved down 14 lines. The rendered Stage 4 additions match the old derived script, with the shared admission inherited before the params block. See `docs/drafts/pwc_backup_stage4_v1/stage4_miner_launch.diff:3,12,75,138` and `inputs_launcher/pkg/package_i45_land.diff:777`. L-APPLY, L-STRUCTURE, P10 and P11 passed on item 45. |
| 2. Installed hook | `W2.installed_hook` checks the current WATCHER and policy markers, the Step 5 directory hand-off, and actual hook calls at normal end, in-loop halt and shutdown. Its driver loads the real matching `kill_switch.py` under its normal module name before importing the installed WATCHER. Historical replay retains its scratch imports. The clean installed check made 1/0/0 calls and the hook-removed control turned red on both trees. See `tests/test_why_report_auto.py:1126,1274,1314,1319` and both fixed logs at line 35. |
| 3. Assertions | The edit table accounts for the test changes. Stage 4 verifies the exact recorded item 45 launcher bytes and requires zero patch fuzz. Why-report retains its existing marker, policy, behaviour, control and mutant criteria. |
| 4. Two trees | The updated Stage 4 test passed 25/25 with item 45 and returned 12/25 on item 25 alone. Land Stage 4's test and recorded diff with item 45. The installed hook passed on both trees, while the whole why-report file was blocked by the same existing dependency failures on both. See the run table. |
| 5. Planted faults | Each of the three Stage 4 mutations failed its named check and each of the three installed-hook mutations was killed individually. See the fault table. |
| 6. Next launcher landing | Run `python3 -u tests/test_stage4_miner_launch.py` on the assembled candidate for any `gate12_launch.sh` change, including B129 round A. L-APPLY checks exact launcher identity even if the old hunks still apply. |

### Test edits

| Location | Reason |
| --- | --- |
| `tests/test_stage4_miner_launch.py:2–20,32–44,429–436` | Describe the added P11 coverage and create a new scratch directory for each run, with a synthetic live-staging stand-in. Import the standard library path and temp-directory helpers and pin the reviewed launcher hash. |
| `tests/test_stage4_miner_launch.py:55–69` | Require exact patch context and retain the bash syntax check. Compare the complete base bytes to the reviewed post-item-45 launcher instead of the pre-landing Git HEAD so that the proof can run on the assembled tree and reject later launcher drift. |
| `tests/test_stage4_miner_launch.py:99–117,126–131,398–402` | Keep the sampler's manifest-derived path equality. Compare the declared live path lexically so the test need not resolve a host path, and exercise actual path resolution and overlap rejection in P4/P5 with a synthetic manifest and staging root. |
| `tests/test_stage4_miner_launch.py:181–210,413` | Run only the shell admission prelude with the current probe and two scratch paths. Require the clear case to reach the params boundary and the durable-only case to refuse with exit 1 and the original reason. Verify preservation of the durable flag and absence of the legacy flag. Redirect the probe's legacy constant and fail the fixture if it tries to alert. |
| `tests/test_why_report_auto.py:1126–1137,1197–1208,1216–1218,1274,1314–1315` | Pass the matching safety source to the subprocess, install the real module under its canonical import name, and clear inherited halt configuration so the existing fake halt remains local to the test. The optional argument defaults to archived scratch resolution in historical checks. |
| `tests/test_why_report_auto.py:1328–1339` | Select the safety module beside the tested policies for the installed WATCHER and its negative control. The historical fallback still uses the archived scratch module. |

### Cut table

| Part | Out or kept | Why |
| --- | --- | --- |
| Item 45 shared stop admission | Kept | It is inherited by the Stage 4 launcher and already calls the shared probe before params. P11 proves the durable-only case. |
| Original Stage 4 additions, including the single-path check | Kept | This is the recorded params block and its P10 check. The inherited shared admission runs first. |
| Scratch import shim for missing safety names | Out | Loading the current real module keeps the installed check on the actual API. |
| Archived why-report replay | Kept | `W2.owner_patch` and the archived behaviour checks continue to exercise the historical copy. |
| Production edits, runbook edits, earlier patches in the output and duplicate delta | Out | The final patch contract limits this package to the three test/recorded paths on top of both prerequisites. |

### Whole-file runs

Each command below was run through `python3 /tmp/lw45-cap.py`, one test file at a time. Logs are under `/tmp/lw45-proof`. Item 45 was temporarily reversed for the item-25-only runs and reapplied afterward. The restored launcher hash is `081a13863e8333d28527b7d9feac63bae997e1ea` from `git hash-object gate12_launch.sh`, exit 0.

| Tree and test revision | Command | Exit and counts | Log |
| --- | --- | --- | --- |
| Item 25 + item 45, original Stage 4 | `python3 -u tests/test_stage4_miner_launch.py` | 1, 12/24, 0 unavailable, 12 failed | `red-stage4.log` |
| Item 25 + item 45, P11 added, before refreshing the recorded diff | `python3 -u tests/test_stage4_miner_launch.py` | 1, 12/25, 0 unavailable, 13 failed including P11 | `red-stage4-new.log` |
| Item 25 + item 45, refreshed Stage 4 | `python3 -u tests/test_stage4_miner_launch.py` | 0, 25/25, 0 unavailable, 0 failed | `green-stage4.log` |
| Item 25, refreshed Stage 4 | `python3 -u tests/test_stage4_miner_launch.py` | 1, 12/25, 0 unavailable, 13 failed | `item25-stage4.log` |
| Item 25 + item 45, original why-report | `python3 -u tests/test_why_report_auto.py --out data/lw45-red-why` | 1, 19/24, 0 skipped, 16/21 faults killed. Installed hook failed and its mutant survived. | `red-why.log` |
| Item 25 + item 45, updated why-report | `python3 -u tests/test_why_report_auto.py --out data/lw45-fixed-why` | 1, 20/24, 0 skipped, 17/21 faults killed. Installed hook passed and its mutant was killed. | `fixed-why.log` |
| Item 25, updated why-report | `python3 -u tests/test_why_report_auto.py --out data/lw45-item25-why` | 1, 20/24, 0 skipped, 17/21 faults killed. Installed hook passed and its mutant was killed. | `item25-why.log` |

The three synthetic model runner checks and `W2.owner_patch` were red before and after the fix. The latter's embedded benching suite returned exit 1 with 20 passed and 10 failed. Its embedded flag suite returned exit 0 with 32 passed. The synthetic Step 5 child and the benching child both report `ModuleNotFoundError: No module named 'optuna'` (`lw45-fixed-why/gates/W2.runner_explains_flagged/fx/models_planted_lgbm/run.log:4` and `lw45-fixed-why/gates/W2.owner_patch/owner_patch_suites.log`, under the proof directory). Four runner mutants could not be credited with clean gates already red. The whole-file why-report green remains unverified.

### Planted faults

| File | Fault | Named result |
| --- | --- | --- |
| Stage 4 | `shared_probe_bypassed` allowed the shell to proceed after the probe found a durable halt | P11 failed, exit 1, 24/25 |
| Stage 4 | `single_file_stop_bypassed` ignored P10's present scratch flag inside the params block | P10 failed, exit 1, 24/25 |
| Stage 4 | `nonempty_staging_accepted` allowed a staged ledger placeholder | P6 failed, exit 1, 24/25 |
| Why-report | `installed_hook_removed` removed the import and call | W2.installed_hook killed it with `hook x0` |
| Why-report | `installed_hook_call_bypassed` retained the import but removed the call | W2.installed_hook killed it with `on: 0 calls` |
| Why-report | `installed_step5_handoff_removed` removed the step-directory assignment | W2.installed_hook killed it with `step5_handoff x0` |

`python3 /tmp/lw45-proof/stage4-faults.py` exited 0 after verifying the three whole-file fault runs and restoring the recorded diff. `python3 /tmp/lw45-cap.py python3 -u /tmp/lw45-proof/why-faults.py` exited 0 with 3/3 mutants killed and the sender guard passed. The latter reused the why-report mutation harness and its proof scratch clone. Temporary mutations are excluded from the package.

## READY

Item 45's inherited Gate 12 admission covers the durable-only halt before the recorded Stage 4 params block, preparation and child launch. The single-path params check alone cannot represent both paths. P11 verified the inherited behaviour on the assembled launcher, with a red result when the refusal was bypassed.

- **Package.** `package_lw45.diff` contains three changed source paths on top of item 25 and item 45. `python3 /tmp/lw45-proof/verify-package.py` exited 0 after applying both prerequisites from the relevant clean `4128f4f` files, running `git apply --check` and `git apply` for the round patch, and comparing all three result files byte for byte. The nested unified diff has one newly added blank context line encoded as a space. Git warned on apply and returned 0. Evidence is in `/tmp/lw45-proof/package.log`.
- **Runbook.** The historical A4 hash literals are out of scope in `docs/drafts/pwc_backup_stage4_v1/SESSION_RUNBOOK.md:326,363`. Its launcher recipe's new derived-script SHA-256 is `3169d5531be4ae11eb6fe6eb8a72d66e72626c32677b10d9929e6475f0bbac5f` (`sha256sum /tmp/lw45-proof/new-derived.sh`, exit 0).
- **Limits.** CPU-only, one file at a time. The user cgroup command was unavailable. The wrapper imposed a 6,000,000,000-byte per-process address-space limit and monitored aggregate descendant RSS against the same threshold. Peak sampled RSS across these runs was 590,356,480 bytes, with no observed memory stop. No additional suite, deployment, or fleet work was run. The runbook's external launcher paths and the project's external proof helper are NOT CHECKED, outside the clone.
- **Hand-landed paths.** None. Proof logs and the why-report scratch clones are under `/tmp/lw45-proof`. Stage 4 scratch is under this clone's `logs/test_stage4_miner_launch*`.
- **Hashes.** The payload hashes follow. `SHA256SUMS` also covers this report and is itself the verification manifest.

```text
132e65b8abee9eb0e011814fd766884b2209e6966638cea71f21fb17054eb5d9  docs/drafts/pwc_backup_stage4_v1/stage4_miner_launch.diff
8026a691405995f5c8b0036df9733feaa97617ae8bbda80a7a9289a1cf15c15c  tests/test_stage4_miner_launch.py
bf5771e6482084e0fb943805609c4c0e9fa53ed774c22a69dd183f22de9d378e  tests/test_why_report_auto.py
53e4d51c38e8b8990a337be27582f0e30aff4d10ea1ea9b2476467b269dff029  docs/drafts/m1_item45_two_tests_20261224/package_lw45.diff
```
