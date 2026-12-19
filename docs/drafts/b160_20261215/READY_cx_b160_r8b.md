## Prior record

### Searches run

The pass-8 search record stands (`READY_cx_b160_r8.stopped_1320.md:3–22`). Its scope was the clone and supplied material.

```text
git rev-parse --short HEAD
  Exit 0, one result, e170f9b.
rg -n -l -i '\bB160\b|\bB166\b|s397a|per-checkpoint-folder lock' docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/
  Exit 0, four matching files (stopped pass-8 record).
rg -n 'optimize_window' agents --glob '*.py' --glob '*.sh'
  Exit 1, zero matches (stopped pass-8 record).
rg -n 'optimize_window' --glob '*.sh'
  Exit 1, zero matches (stopped pass-8 record).
rg -n 'B166' docs/TODO_CONSOLIDATED.md
  Exit 1, zero matches in this clone. The continuation brief names row B166.
```

- **ALREADY RECORDED.** `docs/TODO_CONSOLIDATED.md:400–401` records B160 and the downstream dependency. `attack_inputs/s397a/ATTACK_R6_s397a.md:69` records s397a's result with the former lock. The stopped report records the lead's round-7 `G-NP2-SCOPE` regression on `7606736556c0` and pass 8's restoration of the early refusal.
- **ALREADY RECORDED.** Owner 2026-12-14 08:13 accepted d3's F2 until the d4 per-checkpoint-folder lock. `docs/exchange/to_beta/X-B123-SETTINGS_R3_ALPHA_REVIEW_REQUEST_step1_published_trial_settings.md:14,113–120`, `docs/exchange/to_beta/X-B123-SETTINGS_R4_ALPHA_REPLY_step1_published_trial_settings.md:27,124–136`, and `docs/exchange/to_gemini/X-B123-D3_R1_ALPHA_REVIEW_REQUEST_s381a_text_only.md:27,112–121,143–172` record why a writer cannot detect a competing run's record that was invisible during lookup.
- **NEW measured status for B166.** On VM101, 2026-12-16 13:33–13:36, the lead ran both overlap cases on pass 8 and on main `e170f9b` via `attack_inputs/pass8b/test_resume_overlap_base.py`. Both returned one pass and one failure. Both lost `(2, 200)` and `(2, 201)` when the first resumer paused before its first flush. All rows survived the finalizer pause. The lead also measured 29/31 D6.2 gates on each tree, with the same two red and `G-NP2-SCOPE` green (continuation brief, Prior record).
- **CHANGES A RULING.** None. The owner authorized shipping the overlap as a limit in option A. Searches did not cover the host outside the clone, SER8 archives, the private repository, or project files outside this clone.

The owner's 2026-12-16 13:50 ruling in the continuation brief reads:

> B160 pass 8, option A: Codex finishes with the lock out and runs everything it skipped: the 530 suite, s397a, the identity suites and the mutants. The overlap test ships as a limit test named `..._until_d4`, which d4 must flip. Record the main measurement (rows `(2, 200)` and `(2, 201)` lost on `e170f9b`) as a status on B166.

## READY

The patch matches the stopped pass-8 tracked payload byte for byte (`cmp package_cx_b160_r8.diff package_cx_b160_r8b.diff` in this directory, exit 0, one pair). An AST comparison against `git show e170f9b:window_optimizer_integration_final.py` exited 0 with one matching inner `optimize_window` signature and zero checkpoint lock names. The wrapper forwards to the inner function at `window_optimizer_integration_final.py:4515–4519`.

### B166 status and carried limits

- **B166, two resumers of the same checkpoint.** The finalizer pause retains all 13 rows and advances the sequence from 1 to 2 to 3. The first-flush pause loses exactly the second resumer's two durable rows, `(2, 200)` and `(2, 201)`. Both writers install sequence 2 and the final pair still reports `row6_consistent_transaction`. The checkpoint members, all three Optuna run records and all three verified trial-history entries use the inherited ID in each case (`tests/attack_s397a/test_resume_overlap.py:27–98`). The lead measured the same row loss on `e170f9b`. The independent archive run below reproduced it. This status is closed only by d4 (B166).
- **O3.** A pre-B160 folder named exactly like a label takes precedence over the label's unfinished modern checkpoint (`window_optimizer_integration_final.py:1036–1058`). The context-digest comparison refuses incompatible contexts (`utils/checkpoint_d6_2.py:545`). The round-7 record cites a VM101 inventory of 25 legacy folders with zero configured-label matches (`READY_cx_b160_r7.md:56`).
- **O4.** Prior fault injection used SIGKILL. Power loss mid-write stays in scope under the owner's 2026-12-14 17:13 ruling and is covered by reading in the prior record (`READY_cx_b160_r7.md:57`).
- Label selection's second read checks for `step1_complete` before budget preflight. A concurrent completion after that read can race recovery. Explicit-ID selection stays available (`window_optimizer_integration_final.py:3130–3138`).

### Every changed expectation

| Probe | Expected result and reason |
| --- | --- |
| `tests/attack_s397a/test_resume_overlap.py:27–98`, `test_two_resumers_until_d4[finalizer]` | Both resumers enter and all rows survive when the first already flushed. The lead measured this on main. The current test asserts the exact durable rows and sequences. |
| `tests/attack_s397a/test_resume_overlap.py:27–98`, `test_two_resumers_until_d4[flush]` | The diagnostic's containment expectation is replaced with the exact two-row loss measured on main before the first flush. The earlier rows and the first resumer's rows must survive. |
| `tests/attack_s397a/test_s397a_attack.py:155–191`, `test_second_resumer_enters_while_first_finalizes_until_d4` | The second resumer admits checkpoint ordinal 3 and preserves the member, study and verified history identities. Pass 8 has the same finalizer overlap admission as the explicit-ID path on main. |
| `tests/attack_s393a/test_attack_s393a_merge.py:124–135`, `test_resume_enters_while_original_writer_finalizes_until_d4` | A resume admits checkpoint ordinal 2 while the original writer is paused at finalization and retains the original ID. Main admits the explicit-ID equivalent. The separate post-SIGKILL probe at lines 137–157 still checks inherited identity and a fresh ID after completion. |

### Proof commands

The proof used Python from `/home/michael/venvs/torch/bin`, disabled GPU visibility, capped OpenBLAS and OpenMP at one thread, and disabled pytest plugin autoload and Python bytecode. `OUT` below is `/tmp/cx-b160-r8b.PwAPJf`. Suite logs and standalone proof scripts are in that directory. Commands ran from the clone unless another working directory is given.

| Command | Exit and counts |
| --- | --- |
| `python3 "$OUT/run_lanes.py"` | Exit 0. The script collected exactly 530 distinct nodes from `tests/test_step1_b123_published_trial_config.py` and ran each once across 14 pytest lanes. All 14 exited 0 with 530 passed total (`lanes/m1-nodes.txt`, `lanes/shard-*.log`, `published.exit`). |
| `python3 -m pytest -q -p no:cacheprovider --basetemp "$OUT/pytest-s397-final" --tb=short tests/attack_s397a/` | Exit 0, 26 passed, including both overlap cases (`s397-final.log:14`). |
| `python3 -m pytest -q -p no:cacheprovider --basetemp "$OUT/pytest-identity-final" --tb=short tests/test_b160_step1_run_identity.py tests/attack_s386a tests/attack_s388a tests/attack_s390a tests/attack_s393a` | Exit 0, 49 passed (`identity-final.log:16`). |
| `S90D_SCRATCH="$OUT/screen" python3 -u tests/test_step1_random_screen.py` | Exit 0, 24/24 gates passed and 76/76 suite mutants detected (`random-final.log:66,144–145`). |
| `python3 -u tests/test_s172_d6_2_checkpoint_reconciliation.py` | Exit 1, 29/31 gates, 369 assertions, 22 suite mutants killed. `G-NP2-SCOPE` passed with six assertions, zero sentinel events and zero children. The only reds were `G-RESUME-INTEGRATED` and `G-MISSING-STUDY`, each with SQLite “unable to open database file.” M23's positive control hit the same error and the suite reported INCOMPLETE (`d62.log:36,137,236,350,442–445`). |
| From `$OUT/main`, `PYTHONPATH="$PWD:$PWD/tests" python3 -m pytest -q -p no:cacheprovider --tb=short -rA tests/test_resume_overlap_base.py tests/test_resume_while_fresh_finalizes.py` | Exit 1, 2 passed and 1 failed. The lead's unmodified diagnostic expected containment in both cases. Only its first-flush case failed, naming `[(2, 200), (2, 201)]`. The fresh-writer finalizer equivalent kept all 11 rows (`main-overlap.log:5–6,915–918`). |

The first test run exposed incorrect ordinal expectations in the new probes. The corrected probes distinguish the one-based checkpoint row ordinal from the zero-based Optuna trial number (`test_resume_overlap.py:79–93`, `identity.log:6–9`). The final results above use the corrected tests.

### Mutants

Mutations ran in `$OUT/mutant`, on source copies restored between states. `bash "$OUT/mutate-r7.sh"` and `bash "$OUT/mutate-integration.sh"` each exited 0. Both integration states use `PYTHONPATH="$PWD:$PWD/tests"`. Each pair saved its source delta as `$OUT/<name>.mutation.diff`.

| Mutation and command, identical in both states | Mutated | Restored |
| --- | --- | --- |
| Delete the `n_parallel > 1` resume refusal at `window_optimizer_integration_final.py:3037–3050`. `python3 "$OUT/np2.py"` | Exit 1, one red gate, zero assertions. The gate found zero refusal guards (`np2-mutant.log`). | Exit 0, one green gate, six assertions (`np2-restored.log`). |
| Sort unavailable trial entries by ascending ordinal. `python3 -m pytest -q -p no:cacheprovider --tb=short tests/test_step1_b123_published_trial_config.py::test_order_inside_a_generation_comes_from_the_rows_on_a_legacy_checkpoint` | Exit 1, one failed; order was `[(12, None), (39, None)]` (`order-mutant.log`). | Exit 0, one passed (`order-restored.log`). |
| Record an empty mapping for an unused legacy study lookup. `python3 -m pytest -q -p no:cacheprovider --tb=short tests/test_step1_b123_published_trial_config.py::test_f2_the_study_digest_is_kept_on_a_legacy_checkpoint` | Exit 1, one failed on `{} is None` (`digest-mutant.log`). | Exit 0, one passed (`digest-restored.log`). |
| Refuse a resume by the parent PID before it becomes the second resumer. `python3 -c 'import os, sys, pytest; os.environ["R8B_REFUSE_PARENT_PID"] = str(os.getpid()); sys.exit(pytest.main(sys.argv[1:]))' -q -p no:cacheprovider --tb=short tests/attack_s397a/test_resume_overlap.py` | Exit 1, two failed with `CheckpointResumeError: mutant refused second resumer` (`limit-mutant.log`). | Exit 0, two passed (`limit-restored.log`). |

### Caller inventory

The auxiliary probes used the same CPU environment. The archived proof copy resolves historical Git objects read-only via the clone's `GIT_DIR` with the scratch work directory as `GIT_WORK_TREE`. GPU, rig and worker execution need the lead's environment.

| Caller or source reader | Command and result |
| --- | --- |
| `window_optimizer_integration_final.py:4519`, `window_optimizer.py:1135–1140` | s397a and the published-trial suites above exercise the real wrapper with the CPU d3 fixture (`tests/test_step1_b123_published_trial_config.py:161–169`). |
| `auto_fix_order.py:56–57,84` | From `$OUT/scratch-auto`, `python3 auto_fix_order.py` on a copy of current `coordinator.py` exited 1, zero blocks generated (“Could not find target lines”). From `$OUT/auto-fixture`, the same command on a synthetic input with the expected markers exited 0, generated one pair of blocks. The caller probe below exercised that generated code. |
| `prng_sweep_orchestrator.py:48–59`, `test_three_lane_small.py:1–9`, generated auto-fix blocks | `PYTHONPATH="$PWD" python3 "$OUT/caller-entry.py" "$OUT/sweep" "$OUT/auto-fixture/coordinator.py"` exited 0, three caller paths reached real optimizer preflight with the expected arguments (`caller-entry-final.log`). The sweep's absolute checkout insertion was omitted in the probe, and all three used a fake coordinator. The three-lane script requires an installer before its call. Running these callers onward into the optimizer requires GPU/rig access. |
| WATCHER `agents/watcher_agent.py:506,3722`, `agents/step_runner/command_builder.py:84`, `agent_manifests/window_optimizer.json:23` and stage 1 `tests/test_step1_search_record_stage1.py:342–343` | From `$OUT/proof`, `PYTHONPATH="$PWD:$PWD/tests" python3 "$OUT/search-versioned.py"` exited 0, two gates passed (`search-versioned.log`). The first ran one real optimizer trial with a stub sieve. The second captured WATCHER's argv from its manifest and exercised the CLI handoff with dispatch intercepted. The clone lacks the real versioned publication. The successful harness supplies a scratch versioned fixture. |
| `tests/test_s172_d6_2_checkpoint_reconciliation.py:2431–2478` | The D6.2 script above executed the extracted inner function. The NP2 gate passed all six assertions. |
| `tests/test_step0_switches_item6c.py:460–465,574–595` | From `$OUT/mutant` after restoration, `python3 -u tests/test_step0_switches_item6c.py C-B5 C-B7` exited 0, two gates and the hygiene check passed (`step0-isolated.log)). The earlier shared scratch run passed the two gates and caught unrelated concurrent scratch writes. |
| `tests/test_b160_step1_run_identity.py:144–146` | The identity command above exited 0, all 49 cases passed. |
| `tests/test_step1_random_screen.py:404–422,516,554,565,933,1644`, `tests/attack_s95x/probe_s95x.py:131–133` | Random-screen script result above. From `$OUT/proof`, `S95A_SCRATCH="$OUT/s95x" python3 -u tests/attack_s95x/probe_s95x.py A3` exited 0, one HELD and zero BREAK or ERROR (`s95x.log`). |
| `tests/test_window_anchor_brief2.py:483–535` | From `$OUT/proof`, `PYTHONPATH="$PWD:$PWD/tests" python3 "$OUT/caller-gates.py" test_window_anchor_brief2 gate_route gate_cli gate_np2_bind` exited 0, three passed (`anchor.log`). |
| `tests/test_s172_phase5_d3_5_finalizer.py:1127–1160` | `PYTHONPATH="$PWD:$PWD/tests" python3 "$OUT/caller-gates.py" test_s172_phase5_d3_5_finalizer f31_failure_propagates_through_optimize_window` exited 1, one failed in each of `$OUT/proof` and `$OUT/main`. F31's source check found a `return results` before canonical finalization on both trees and stopped before its extracted behavioral arm (`finalizer.log`, `finalizer-main.log`). |
| `tests/test_step1_screen.py:311–324,587` | From `$OUT/proof`, `PYTHONPATH="$PWD:$PWD/tests" python3 "$OUT/caller-gates.py" test_step1_screen gate_default_wiring gate_route` exited 0, two passed (`screen-reader.log`). |
| `tests/test_step1_b123_s359a_round.py:225–232` | From `$OUT/proof`, `python3 -m pytest -q -p no:cacheprovider tests/test_step1_b123_s359a_round.py::test_c2_preflight_call_comes_before_any_study` exited 0, one passed (`skip-reader.log`). |
| `docs/window_optimizer_integration_final.py:1860–1876`, `window_optimizer_integration_final_INTEGRATED.py:123,232` | From `$OUT/proof`, `PYTHONPATH="$PWD" python3 "$OUT/standalone.py"` exited 1, one pass and one failure. The docs copy's wrapper reached its stubbed `WindowOptimizer` call. The other copy's installer raised `NameError: results` after `NameError: prng_base`, before method binding (`standalone.log:14–28`). These files define their own optimizer functions. `git diff --exit-code e170f9b -- auto_fix_order.py coordinator.py docs/window_optimizer_integration_final.py window_optimizer_integration_final_INTEGRATED.py` exited 0 with zero source changes. |

**Lead proof pending.** The target-main committed NEW proof requested in stopped pass 8 needs an owner landing candidate and the resulting commit for the lead's targeted proof and BASE-cache comparison. The builder contract disallows creating that proof commit, branch or push. This package was tested and unpacked using the existing commit and file copies.

### Package verification and changed-file SHA-256

`git diff --check e170f9b -- . ':(exclude)AGENTS.md'` exited 0 with zero diagnostics. The tracked patch excludes the clone-only build contract. The new-files directory carries the 12 prior landing additions plus the new overlap test. Earlier delivery packages and supplied attack inputs are local evidence. Using `git archive e170f9b` for the 13 tracked payload paths, `git apply --check`, `git apply`, copying the additions, and `sha256sum -c "$OUT/payload.sha256"` all exited 0. All 26 reconstructed paths matched.

Paths below for the 13 additions are relative to the repository. The copies under `r8b_new_files/` use those same paths and hashes. The report's own digest and the delivered copies are listed in `SHA256SUMS_cx_b160_r8b`. Running `sha256sum -c SHA256SUMS_cx_b160_r8b` from this directory exited 0 with 15 matches.

```text
f9c94b0b12b9251577f4649bfaae37983593a187eb05e670bec5121db6ef3fb4  docs/drafts/b160_20261215/package_cx_b160_r8b.diff
01c6d02f183d0098927169d4323e13c6467c4cd0eba423105cfa7f6280b26d9e  chapter_13_orchestrator.py
ffc6384930cc4db2abb2ab4973a229c3ecc65bed4ade096f50dca5832ce391e5  database_system.py
ae42e5a5a2e4e267fe34729d7ef34b1c9b26b1bb17d96f83737f6c77dabb7c71  tests/attack_s332a/test_s332a_attack.py
f58ac74b7d131d9e3be2635398272afcd2d31d8e00945562d5c8ad666ee41fc2  tests/test_step1_b123_published_trial_config.py
da6080be4a0714130b508eaa9d5b399d107b6f698d44fe3f9f87439b9bf04cba  tests/test_step1_b123_s363a_round.py
366ee01044c6334a8b3da5cf8471747c87f1bacb795aaa88ae3aaf199864a35e  tests/test_step1_b123_s370a_round.py
e3e3968001dcdecf9ab92373b98df6d91a92ab0175d789baa57cb092d2ae55fa  tests/test_step1_b123_s375a_round.py
03a9493fc0ab40809c0c4485b12b66bc2410cb146c8fc59932f4455767187bbc  tests/test_step1_b123_s379a_round.py
e7ea72966cdfab86ef5b679f10c8fe5cef28208e252fd3ac07b504e567d22ebb  tests/test_step1_random_screen.py
fa97a9bbf4f7444590111ce7c592476a2fa47cdaeb890290a3a534013f0a4ded  utils/checkpoint_d6_2.py
8d66476b0052d8464c9c375d0235fd0af38dc3767398cc0ae36db5a1da01d6bd  window_optimizer.py
ee5b57a826938e80117a1e514cb191f97ec2198cc36ca4ae2627539e4cd219dc  window_optimizer_bayesian.py
9a9ee1add12153178f0fd80dd4cc972b3a42aa95dd4b7440551fc656c6c484c2  window_optimizer_integration_final.py
7e7898463087cecfd7a92b258b0b0234d6bd6e0f6f17c021b4e0a67006c40c5d  docs/drafts/b160_20261215/READY_cx_b160_r2.md
f1d0fcdd03951047a280c57fb37b633272f3250648a80227f38748f3599363ca  docs/drafts/b160_20261215/READY_cx_b160_r3.md
6ea774cd634d2218ff2528a73eecd854b7fef8afea7f27b64c2e7537b78c7759  docs/drafts/b160_20261215/READY_cx_b160_r4.md
8da9485ed9cb0e5e23e368c9b248d7906d38a62b8d3ae572f9ecb4d0f343ecc3  docs/drafts/b160_20261215/READY_cx_b160_r5.md
3b47159617f624ed2b3e27c5cd397c912936b16e56a7fd678c4586f429c65682  tests/attack_s386a/test_attack_s386a_b160.py
8077aa13296f0f9ff2c608a666f0410363d68d81e085160569a55ee9157ffacc  tests/attack_s388a/test_attack_s388a_b160.py
62c7325410dacc8354a318d80f0f5ed984c565b10cf6f5354f9b9fd9dbbada86  tests/attack_s390a/test_attack_s390a_b160.py
7aad700d5441726cec1f84608eedef15736f3c18a94303d83e0580a49f3e7a5b  tests/attack_s393a/test_attack_s393a_merge.py
c26e8c1cfabc45b74368d57bcb798fec2bb5583fd3a5cfd7dee1bdc2cd8d3a4a  tests/attack_s397a/test_resume_overlap.py
ba312b237040e08ce9fce213a2152cbf15cd447e31289ee781281fc60f4a4a1c  tests/attack_s397a/test_s397a_attack.py
a8ca69221fba71a14cd1972a1fd571cf005bb4878d6129367b3952a204b1a80f  tests/attack_s397a/test_s397a_legacy_bodies.py
cc348f0ec3f99694b84ccc57459963844febcbf8df747687f65e444a43d0c348  tests/test_b160_step1_run_identity.py
6baa9bdbff342ab02f43b0538b5baa064d7c3c7fdbab7580de7c35b128bb4f89  utils/step1_run_identity.py
```
