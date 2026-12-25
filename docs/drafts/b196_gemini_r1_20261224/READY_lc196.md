BUILT: yes
## Prior record

Base: `496fa25823fb7f145136ff13d168e01042ddc86a`. The first command, `git rev-parse --short=7 HEAD`, exited 0 and printed `496fa25`. B196 and B119 are recorded in `docs/TODO_CONSOLIDATED.md:487` and `:409`. The owner’s 20-fold decision is quoted in the brief. The input attack reported BREAK 0, GAP 8 and NIT 4 against the earlier package (`inputs_launcher/attack/ATTACK_l066a.md:19-39`).

`git apply inputs_launcher/pkg/package_b196_land.diff` exited 1 on the B35 hunk. Applying with `--exclude=tests/test_b35_step2_pin_default.py` exited 0. The two B119 byte literals were refitted at `tests/test_b35_step2_pin_default.py:425-428` around the intervening B137 declaration and its independent byte check at `:429-430` and `:441-444`.

Proof and scratch are in `/tmp/lc196.jIjSHP`, including `test`, `mutants.py`, `baselines.py`, and the logs named below. The CPU runner hid GPU devices, set a per-process virtual-memory ceiling of 5,859,375 KiB for pytest and its children, and ran one test file at a time. The external SER8 wrapper named in `CLAUDE.md:265` is NOT CHECKED, outside the clone. The external owner-ruling sources named in `CLAUDE.md:250` are NOT CHECKED, outside the clone.

## Brief points

| Point | Change and evidence |
|---|---|
| 1. G1 | `tests/test_b136_step5_all_families_failed.py:1216-1221` requires one B119 switch in WATCHER’s command and drops it from the historical script’s argv only. The `c832b4f` test at `:1252-1264` still requires exit 0, “No winner determined” and continued WATCHER operation without loopback. |
| 2. G2 | `tests/test_step5_old_vmap_guard.py:986-998` checks the parent switch exactly once and passes the original argv to the new script. At `:1026-1031`, each new child is required to carry one `--k-folds 20` pair before that pair is removed for exact comparison. The gate still checks the four children, exit codes, file set, contents and sidecar hashes at `:1032-1040`. |
| 3. Strictness | Extra options and duplicate switches were planted separately at both historical command boundaries. G2 also refused a different fold count, a duplicate pair and an extra child option. The table gives each result. |
| 4. G5 and G6 | `tests/test_b196_compare_test_holdout.py:254` covers 0.30 with the shipped fold and full diagnostics settings, verifying the child CLI, effective folds, split indices and receipts. At `:272`, 0.1379 holds out the first 27 shuffled rows in each family. At `:285`, a standalone neural-net CLI writes its real sidecar from a synthetic checkpoint and records 27 held-out rows without a compare receipt. |
| 5. Related tests | The audit below records the file and line, what each comparison sees and the run status. The LL registry byte failure was reproduced verbatim on the base. |
| 6. Switch and paths | The hand-landing list has four inherited paths and two added paths. Both manifest entries are true and WATCHER requests 20 folds. The registry and direct CLI default off, as detailed below. |
| 7. Limits | One sentence for each of G3, G4, G7, G8 and N1–N4 is in READY, with the original attack references. |

## Cut table

| Part | Out or kept | Why |
|---|---|---|
| Parsed share, parent handoff and child flag | Kept | All family commands need the requested share (`meta_prediction_optimizer_anti_overfit.py:4967,5052,895,951-952`). |
| Default-share omission | Kept | Keeps the default command and files identical to explicit 0.2 (`tests/test_b196_compare_test_holdout.py:171`). |
| Compare summary and child share records | Kept | Record the forwarded share at `meta_prediction_optimizer_anti_overfit.py:913-914,5172-5173`. |
| Manifest switch and B35 byte anchors | Kept | Applies the owner’s 20-fold decision and keeps the byte check exact (`agent_manifests/reinforcement.json:123-126,193-198`, `tests/test_b35_step2_pin_default.py:425-451`). |
| Three round-one test extensions | Kept | Adapt the two historical invocations and cover the three missing share cases. |
| Further runtime, registry and documentation edits | Out | This round’s patch contains test changes only beyond the input package. G3, G4, G7, G8 and N1–N4 are recorded limits. |

## Planted faults

Each row used the selector linked in the brief-points table. `python3 -B "$scratch/mutants.py"` ran each plant as a separate pytest process and restored the original bytes. All rows exited 1 with one failed test.

| Fault | Test and observed failure | Log |
|---|---|---|
| Extra unknown parent option | G1, the historical parser kept the extra option and exited 2 | `G1-extra.log` |
| Duplicate parent switch | G1, the count assertion stopped the dispatch, leaving no historical result | `G1-duplicate.log` |
| Extra unknown parent option | G2, both parsers exited 2 | `G2-extra.log` |
| Duplicate parent switch | G2, switch count was 2 | `G2-duplicate.log` |
| Forward 19 folds | G2, child value was 19 | `G2-other-fold.log` |
| Forward the 20-fold pair twice | G2, child fold option count was 2 | `G2-duplicate-fold.log` |
| Extra unknown option in the stubbed child | G2, exact child argv comparison was false | `G2-extra-child.log` |
| F07, forward only above 0.2 | Below-default case, child command had zero holdout flags | `F07.log` |
| F13, emit compare receipt in standalone mode | Standalone case, saved sidecar held the compare receipt | `F13.log` |
| F17, drop the share when fold forwarding is on | Shipped-settings case, child command had zero holdout flags | `F17.log` |
| F19, drop the share when diagnostics are on | Shipped-settings case, child command had zero holdout flags | `F19.log` |

## Red and green runs

The commands below use `$scratch=/tmp/lc196.jIjSHP` and the selectors in the brief-points table. `PYTHONUSERBASE="$scratch/userbase"` supplied import-only Optuna names where required. It leaves study and sampler execution unavailable. The B196 tests used their own existing import fallback. Python module discovery exited 0 and found Optuna, ijson and LightGBM absent in the native environment.

| Command or selector | Red or baseline | Fixed package |
|---|---|---|
| `bash "$scratch/test" -q` with the G1 selector | Input package, exit 1, 1 failed. Historical Step 5 exited 2 on `--apply-compare-k-folds` (`g1-red-final.log`). | Exit 0, 1 passed (`G1-green.log`). |
| `bash "$scratch/test" -q` with the G2 selector | Input package, exit 1, 1 failed. Old parent exited 2, current parent exited 0 (`g2-red-shim.log`). | Exit 0, 1 passed (`G2-green.log`). |
| `bash "$scratch/test" -q tests/test_b196_compare_test_holdout.py` | HEAD Step 5 with the final tests, exit 1, 6 failed and 3 passed (`B196-base.log`). Standalone records turned red with F13. | Exit 0, 9 passed (`B196-green.log`). |
| `bash "$scratch/test" -q tests/test_b136_step5_all_families_failed.py` | Base rerun of the eight red cases plus G1, exit 1, the same eight red and G1 green (`b136-base-reds.log`). | Exit 1, 201 passed, 8 failed, 1 skipped (`b136-file.log`). The red cases had matching assertions on base, including ijson-specific error text versus JSON fallback text. |
| `bash "$scratch/test" -q tests/test_step5_old_vmap_guard.py` | Exit 1, 3 passed and 30 failed (`vmap-base.log`). | Exit 1, 3 passed and 30 failed with the same test IDs and dependency errors (`vmap-file.log`). The audited subprocesses strip the shim environment at `tests/test_step5_old_vmap_guard.py:618-624`. G2 is among the three passing gates. |
| `bash "$scratch/test" -q tests/test_b35_step2_pin_default.py` | Without shim, exit 1, 79 passed and 8 failed (`b35-base-native.log`). | Without shim, exit 1 with the same counts and messages (`b35.log`). With the shim, exit 0, 87 passed (`b35-shim.log`). |

The first native G1 and G2 attempts hit missing Optuna before testing the switch. G1 exited 4 with one collection error (`g1-red.log`). G2 exited 1 with one failure (`g2-red.log`). Scratch logs distinguish pytest’s exit status from the old parser’s exit code.

## Related Step 5 command and manifest checks

I searched tracked tests for WATCHER Step 5 argv construction, historical script loads, references to the reinforcement manifest, and comparisons to fixed argv, manifest text or defaults. The historical Step 5 entry points fed live WATCHER argv are G1 and G2 above. Other relevant paths and their measured status follow.

| File and line | Relevant comparison and result |
|---|---|
| `tests/test_b35_step2_pin_default.py:425-451` | Fixed reinforcement manifest bytes with exact B119 allowances. Package with shim, exit 0, 87 passed. |
| `tests/test_registry_ll_register.py:301-311,390-444` | Committed manifest bytes against the old owner-command result. `python3 -B tests/test_registry_ll_register.py` exited 1 on both trees, 8 passed and 1 failed each. The failure text is identical and names the reinforcement manifest at HEAD (`registry-ll-package.log`, `registry-ll-base.log`). The suite uses `git show HEAD` at `:413` and stops before reaching the repo-cwd stub at `:361,377`. |
| `tests/test_why_report_auto.py:992-998,1346,1456-1470` | Compares both WATCHER builders using the same historical scratch manifest. The scratch copy starts at `5f6c192`, and the current reinforcement manifest is not in the copied overlay at `:83-85`. `git show 5f6c192:agent_manifests/reinforcement.json` piped into JSON parsing exited 0 and showed no switch declaration in its defaults. Full file unrun because its process check reads `/proc/<pid>/stat` at `:392`, NOT CHECKED, outside the clone, and its owner replay runs nested test files at `:1111-1112`. |
| `tests/test_flag_model_binding.py:1329-1358` | Installed-WATCHER gate and argv parity with two copies using the historical manifest. `test_gate[W3.installed_watcher]` exited 0, 1 passed (`w3-manifest.log`). |
| `tests/test_watcher_applied_record.py:399-407,914-933` | WATCHER argv parity and typed shipped-manifest defaults. N01, N06 and `test_registry_covers_manifest_defaults` exited 0, 3 passed (`applied-related.log`). |
| `tests/test_watcher_loop_lane_a.py:1254-1301,1372-1446` | G21 compares old and current WATCHER with the same shipped manifests. G40 checks the Step 5 diagnostics settings. Script `--only G21` and `--only G40` each exited 0, 1 passed (`lane-G21.log`, `lane-G40.log`). |
| `tests/test_why_report_flags.py:383,1072` | WATCHER no-flags control and builder source comparison. Both selected nodes exited 0, 4 passed (`why-flags.log`). |
| `tests/test_registry_diaglevel.py:140` | The shipped manifest defaults pass Step 5 type validation. Script exited 0, 3 passed (`registry-diag.log`). |
| `tests/test_b119_compare_k_folds.py:161-166`, `tests/test_s453a_b119_attack.py:176-210`, `tests/test_s463a_b119_attack.py:243-251`, `tests/test_s468a_b119_attack.py:298-317`, `tests/test_s477a_b119_attack.py:40-120`, `tests/test_s484a_b119_attack.py:90-110` | Separate fold defaults, bounds and synthetic dispatch controls. Pytest exited 0 for each, with respectively 7 passed, 10 passed, 9 passed, 17 passed and 1 xfailed, 25 passed and 3 xfailed, and 17 passed. Logs use the suite basenames. `test_b119_attack_s548a.py` also exited 0, 9 passed. |
| `tests/test_watcher_fixes_r14_r15_r17_b21.py:67-80,98-120,328-353` | Captured WATCHER results and archived diagnostics, including a real pointer read at `:116`. Unrun under the made-up paths rule. The relevant assertions check verdict text. |
| `tests/test_loop_wiring.py:95,107-147,480-507` | Step 6 dispatch and Chapter 13 parity, with no Step 5 argv comparison. Unrun because W02 dispatches Step 6 and the harness has a `/proc/<pid>/stat` reader at `tests/fixtures/loop_replay/loop_harness.py:282`, NOT CHECKED, outside the clone. |
| `tests/test_s115_study_reuse.py:237-265,334-366`, `tests/s115_step5_tree.py:92-111` | Explicit CPU Step 5 CLI and real study persistence on temporary fixtures. Unrun because real Optuna and LightGBM are unavailable. The test supplies its own argv. |

## Hand-landed paths and patch checks

- From B196 land, `agent_manifests/reinforcement.json`, `meta_prediction_optimizer_anti_overfit.py`, `tests/test_b35_step2_pin_default.py` and `tests/test_b196_compare_test_holdout.py`.
- Added by this round, `tests/test_b136_step5_all_families_failed.py` and `tests/test_step5_old_vmap_guard.py`.
- The round delta extends the inherited B196 test as well. WATCHER’s manifest has `parameter_bounds.apply_compare_k_folds.default=true` and `default_params.apply_compare_k_folds=true`, alongside `k_folds=20`, diagnostics enabled and level full (`agent_manifests/reinforcement.json:123-126,193-208`). The registry’s `default=False` describes the direct Step 5 argparse default (`agents/registry/parameter_registry.py:381-387`, `meta_prediction_optimizer_anti_overfit.py:4812-4815`). WATCHER’s deployment default comes from its manifest merge (`agents/watcher_agent.py:2612-2624,3122-3130`).
- `git apply --check --whitespace=error-all` exited 0 for the full package on the six affected paths’ clean base state and for the delta on the refitted prior landing. `git apply --cached --check --whitespace=error-all` exited 0 against a scratch index from `git read-tree 496fa25`. Both patches applied in scratch, and 12 `cmp` checks against the six landing files exited 0. `git diff --check` exited 0 on the tracked landing paths.

## READY

- G3. On the small windows measured by the attack, 20 folds can yield one-row folds with zero scores (`ATTACK_l066a.md:27`).
- G4. An existing five-fold study retains the base name, so repeated 20-fold runs can keep opening fresh studies (`ATTACK_l066a.md:28,99-111`).
- G7. A CLI share of 0.985 on 200 made-up rows can start every family before failing for lack of training rows (`ATTACK_l066a.md:31`).
- G8. Runtime at 20 folds on real rows is unmeasured (`ATTACK_l066a.md:32`).
- N1. Passing 0.2 explicitly yields the same record as omission, with the count in `step5_split.n_test` (`tests/test_b196_compare_test_holdout.py:171-204`).
- N2. The earlier READY predates the manifest switch and lists two paths, while the hand-landing list here records its four paths plus this round’s two additions (`inputs_launcher/pkg/READY_lb196.md:83-88`).
- N3. The consolidated to-do lines 409 and 487 and Chapter 6 lines 985 and 1257 still describe the earlier state (`ATTACK_l066a.md:38`).
- N4. The registry describes the direct CLI default and the manifest supplies the WATCHER default (`agents/registry/parameter_registry.py:381-387`, `agent_manifests/reinforcement.json:123-126,197-198`).

| Changed file | SHA-256 |
|---|---|
| `agent_manifests/reinforcement.json` | `10f5159baadc2f0b7b910be80014d44cd78c8ab64a31ea5bf8942894b811316e` |
| `meta_prediction_optimizer_anti_overfit.py` | `d18b8a8e506c5d0b0439d82a639e18d9ce1f55bc22f2eef386cfa94dbcb0fa03` |
| `tests/test_b136_step5_all_families_failed.py` | `d9c702a701ab0b86d0ce3239fa6207e7f6597a102c8fdd697f4a537ba04f7fdb` |
| `tests/test_b196_compare_test_holdout.py` | `739bf90fbad806fe4bd9b1b08763915f074347779c6a9a71e9be51169ac1379e` |
| `tests/test_b35_step2_pin_default.py` | `473cddd8ec393d159aa8d19094ab750de9896a5e1080400f48e509ba3e0349e7` |
| `tests/test_step5_old_vmap_guard.py` | `a3f3e5ec27d497d6cfd34f94cf75b7a07a9e7963a7d76c3cbd7ddbfa8466fca3` |
| `docs/drafts/m1_b196_fix1_20261224/package_lc196.diff` | `59ee50aeb7125c57ec3717e70b6c28462f28b4d5e9fa24a1cb3672d5245c86fe` |
| `docs/drafts/m1_b196_fix1_20261224/delta_since_b196_land.diff` | `9d1675eb2ec4876ae3900315dcc649f7576502676de8d27a60ca149e459aee13` |
| `docs/drafts/m1_b196_fix1_20261224/READY_lc196.md` | Recorded in `SHA256SUMS` after finalizing this file. |
| `docs/drafts/m1_b196_fix1_20261224/SHA256SUMS` | The checksum list records the other nine files. |
