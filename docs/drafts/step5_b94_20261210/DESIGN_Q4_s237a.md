# B94 round 2, Beta Q4: check and fix options (s237a, 2026-12-11)

1. **Beta's Q4 is CONFIRMED, and it is wider than Beta wrote.** A stop can also leave the pair of a family that succeeded but did not win. WATCHER's resume then skips Step 5 and Step 6 loads it.
2. **Yes, main has the same fault today, before any B94 change.** It needs no injected fault: if WATCHER dies while a child is finishing, the child exits 1 with its pair in place. Shown with real xgboost, catboost and lightgbm children.
3. **Q6 is CONFIRMED (theoretical).** Both Q2 reader points are CONFIRMED.
4. **Recommended: option D.** A compare child writes its sidecar into its family folder, and only the parent writes the canonical one, last. No WATCHER change. In a scratch prototype, stranded pairs fell from 19,394 of 59,944 fault cases (round 2) to 0 of 63,021. It also closes Q6.
5. **The cost is in the tests.** 7 of 110 cases must be rewritten, the stub children of nine test files must write where the parent says, and `e2e_step5_shim.py` needs a small change. Two owner questions, in section 7.

Nothing here measures hit rate. Nothing is built: the code in `probe_s237a/` is a scratch prototype. No tracked file was changed.

## Prior record

**Searches** (main `345da3d`, hits read in context unless marked):
- `/bin/grep -rlE "failed child|stranded|freshness skip|canonical sidecar|compare child"` over `docs/PROJECT_FILE_CATALOG.md`, `TB_RULING_*` (covers the requests), `PROPOSAL_*`, `CHAPTER_*`, `*_AUDIT.md`, `TODO_CONSOLIDATED.md`, `BACKLOG.md`, `LEADS.md`, `docs/exchange/`. 26 files. Read: the to-do hits, both B94 reviews, the round 2 reply and the hits in X-W3-BINDING R2 and X-ITEM6-PLAN R1. The others were not opened.
- `/bin/grep -lE "B94|failed family|failed child|freshness|compare mode|rule 9|hash"` over `logs/e2e_session/OWNER_RULING_*.txt`, then the B94, Step 5 and hash lines.
- To-do rows B15, B23, B35, B94, B109, B123, B129 and `:114`; hash survey `:315-375`.

| Found | What it settles |
|---|---|
| `X-B94-COMPARE_R2_BETA_REVIEW.md` Q2, Q4, Q5, Q6 | The points checked here |
| `docs/exchange/RELAY_PROTOCOL.md:53` | At most three rounds per thread. The next is the last |
| `SURVEY_FILE_HASH_20261202.md` B15 | Record the sha256 of each file compare mode copies, and check it on restore |
| Same file, C1 and C2 | WATCHER accepts and skips by existence and time. Both need a design |
| `docs/TODO_CONSOLIDATED.md:244` (row B35) | Survey B15 and stages H1-H5 (WATCHER compares hashes) are open there. **To-do row B15 is a different item (selfplay)** |
| `OWNER_RULING_file_hash_policy_20261202.txt` | Hashes are policy, closed a few lines at a time. H3: a mismatch fails the step. H5: a matching hash may override a newer date, after H2 |
| `OWNER_RULING_open_questions_20261209.txt:13-15` | A failed family's files are cleared or put back; its sidecar sha256 is recorded; a refusal restores the baseline |
| `OWNER_RULING_four_track_lanes_20261209.txt`, 13:56 | Fix Beta's objections first |
| `X-ITEM6-PLAN_R1_BETA_REVIEW.md:69` | For the loop: a freshness skip is valid only if the artifact verifies against this cycle's inputs |

**No owner ruling decides how Q4 is fixed.** The rulings point to hash checks in WATCHER, as separate later stages.

| Item | Label |
|---|---|
| Q4 failed child's pair; Q6; the Q2 readers; Q5 tests | ALREADY RECORDED (Beta R2) |
| A successful, not chosen child's pair is stranded too | NEW |
| WATCHER's death causes it with no injected fault | NEW |
| On main, `--step2-apply on` with a failed last child leaves that child's pair with no fault at all | NEW for main; the B94 package already fixes it |
| Options A to E | NEW. B is the direction of C2/H2 |

No CHANGES A RULING item. **Not searched:** the host, ser8, the private repository, the rigs, and agent folders other than the two staged trees.

**One correction to the brief:** the round 1 code is not main. Nothing of B94 has landed. Three versions were tested:

| Name | Code | sha256 |
|---|---|---|
| main | `345da3d` | `db3584b4605c` |
| R1 | `b94-20261210` | `1bd400ce0f04` |
| R2 | `b94r2-20261210` | `8238f3be9240` |

## 1. Beta Q4

Line numbers are R2's `meta_prediction_optimizer_anti_overfit.py` unless another file is named.

| Claim | Verdict | Evidence |
|---|---|---|
| `ENOSPC` at the failed child's sidecar archive strands its pair, R1 and R2 | CONFIRMED, **and on main** | `:443`; main `:380` |
| An interruption at the new early summary write does so on R2 only | CONFIRMED. Main and R1 finish with the right winner | `:418` |
| The escalation text says to resume at the failed step, without forcing it | CONFIRMED | `agents/watcher_agent.py:1935-1936`, `:1984` |
| On resume the time check skips Step 5 | CONFIRMED, if the inputs are unchanged | `agents/watcher_agent.py:1061-1092`, `:2251-2286` |
| The file verdict passes | CONFIRMED | `:1378-1430` of the same file |
| The Step 5 health check is bypassed | CONFIRMED by reading | `:3683-3696` of the same file |
| Step 6 loads the failed family's model | CONFIRMED up to the model loader, which is a stub here | `prediction_generator.py:463-482`, `:570-610` |

**How it was run.** Real compare runner with stub children; WATCHER's real `run_step` and `evaluate_results`, with the fleet and preflight checks stubbed; Step 6's real constructor with a stub loader. xgboost should win; lightgbm is the stranded family.

| Where Step 5 stops | main | R1 | R2 | D2 prototype |
|---|---|---|---|---|
| No fault (control) | xgboost | xgboost | xgboost | xgboost |
| Disk full at the failed child's sidecar archive | **lightgbm** | **lightgbm** | **lightgbm** | that copy no longer exists |
| Interrupted at the early summary write | xgboost | xgboost | **lightgbm** | past the skip |
| Broken pipe at the "child exit" print | **lightgbm** | **lightgbm** | **lightgbm** | past the skip |
| Killed just as the failed child exits | **lightgbm** | **lightgbm** | **lightgbm** | past the skip |
| Disk full or killed just after a *successful* lightgbm | **lightgbm** | **lightgbm** | **lightgbm** | no such copy / past the skip |
| `--step2-apply on`, catboost (last) fails, **no fault** | **catboost** | past the skip | past the skip | past the skip |

- A family name is the model Step 6 loads after the resume skipped Step 5.
- "Past the skip" means WATCHER goes on to run Step 5 again. My sandbox then stops it at the dataset check, so the rerun itself was not exercised. Step 6, run directly, refuses those files.
- The last row is not reachable with the shipped settings: the manifest's `step2_apply` is null.

### It can happen without an injected fault

WATCHER starts Step 5 in its own session, unbuffered, with its output in a pipe (`agents/watcher_agent.py:3366`, `:3385-3394`). If WATCHER is killed, Step 5 lives on and the next `print` fails. A child prints `FINAL RESULTS` after saving its sidecar (`:4325`), so it exits 1 with a whole pair. The parent then fails at its own `print` (`:477`), just before the clear at `:482`.

- **Real children** (CPU fits, synthetic rows, output reader closed during the fit): xgboost, catboost and lightgbm each exited 1 with a whole pair. The three controls exited 0.
- **Runner with stub children, WATCHER stand-in killed:** main, R1 and R2 all left lightgbm's sidecar canonical.

VM101 ran out of memory on 2026-12-10 at 20:03 (owner ruling file, 20:11 entry). I agree with Beta's LIVE label. I found no real case: the only `child exit` line in main's `logs/` and the `~/run06r*` logs is from Beta's own review.

**What limits it:** the item 6 loop forces its steps, so it never skips (`agents/watcher_loop.py:1686`). `--force-step 5` avoids it by hand.

### Every stop point

s231a's fault harness, with a new check for whose pair is canonical after a stop. These are counts of stop points, not chances.

| On disk after the fault | main (37,743) | R1 (55,717) | R2 (59,944) | D2 (63,021) |
|---|---|---|---|---|
| Failed child's matching pair | 3,472 | 1,588 | 2,144 | **0** |
| Successful, not chosen child's matching pair | 13,191 | 16,276 | 17,250 | **0** |
| Canonical sidecar cut off | 1,074 | 962 | 786 | **0** |
| Valid sidecar, wrong or missing model | 480 | 1,218 | 38 | **0** |
| Run "ends normally" without the sidecar (Q6) | 4 | 21 | 42 | **0** |

A cut-off sidecar matters as well. By reading, it looks fresh, so Step 5 is skipped, the file verdict fails, and WATCHER gives the same resume advice again.

## 2. Beta Q6 and Q2

**Q6: CONFIRMED, theoretical.** One `EIO` from `stat` on the archived winner sidecar at the final copy:

| Code | Exit | Canonical sidecar |
|---|---|---|
| main, R1 | 0 | present, the winner's |
| R2 | **0** | **missing**, and the summary looks finished |
| D2 | error, recorded in the summary | missing, so Step 5 reruns |

The cause is `os.path.exists`, which answers "no" when the look-up itself fails (`:88-93`).

**Q2: both CONFIRMED** on an R2 run stopped in the winner copy:
- `--regrade` counts it: 1 compare summary found, 0 expected (`training_health_check.py:1849-1858`).
- `compare_step5.py` prints the winner and 0.9 and does not say the run is incomplete (`docs/drafts/step5_rerun_20261208/compare_step5.py:104-118`).

## 3. Options for Q4

Sizes are added lines of production code. D and E were measured on prototypes; A, B and C are estimates.

| | A. Marker file | B. WATCHER asks for evidence | C. All child files in scratch folders | **D. Only the sidecar is held back** | E. Parent moves the sidecar first |
|---|---|---|---|---|---|
| Files | Step 5, Step 6, other readers | `agents/watcher_agent.py`, Step 5 | Step 5, shim | Step 5, shim | Step 5 |
| Lines | ~40-60 | ~50-80 | ~80-120 | 36; 65 with Q6 and hardening | 6 |
| Closes Q4 | Only together with D's idea | On the resume-at-5 route | Yes | **Yes** | No, only narrows it |
| WATCHER change | None claimed, but see below | **Yes** | None | **None** | None |

**A. Marker.** Without a WATCHER change, the resume still skips Step 5. Step 6 then refuses, and WATCHER advises resuming at Step 6, which refuses again. The marker works only if the sidecar is also kept out of the canonical place, and that is option D. Every other reader would need to know the marker too (`models/inference_bundle.py:264`, `chapter_13_orchestrator.py:672`, `:753`).

**B. WATCHER evidence.**
- *Closes:* a resume at Step 5. It fits the recorded C2/H2 direction best.
- *Leaves:* a start at Step 6 and every other reader still take the stranded pair. Single-model runs write no summary, so they need another kind of evidence. Pairs from before the change would rerun Step 5 once.
- *Overlap with B109:* **no line overlaps.** The freshness function (main `:1061-1092`, B109 tree `:1377-1408`) and the freshness block (main `:2251-2286`, B109 tree `:2587` on) are identical in both. A sketch patch applied cleanly to the B109 file, and a three-way merge gave the same file.
- *Order:* either works. I would land B109 first, because Beta reviewed those bytes; B then shifts by 316 lines. B's own tests must cover B109's use of skipped steps.

**C. Scratch folders for everything.**
- *Closes:* all of Q4. It also stops a left-over child from overwriting a canonical model file.
- *Risk:* the winner's sidecar would name a checkpoint in the scratch folder. Either Step 6 loads from there, or the parent rewrites the sidecar and its recorded hash changes. The rollback code and its tests would be redone. Too large for the last round.

**D. Hold back the sidecar (recommended).**
- *Change:* the parent gives each child the path of its family folder in an environment variable, read only when `S88_COMPARE_MODELS_CHILD` is set. The three sidecar writers use it (`:1680`, `:3763`, `:3847`). The parent publishes the winner's or the baseline's sidecar last: read, check the recorded sha256 (winner), write a `.tmp`, replace.
- *Why it works:* every reader already treats a missing sidecar as "no model". A resume reruns Step 5, and Step 6 refuses. No reader has to learn anything new.
- *Leaves:*
  1. A stop between the publication and the end of Step 5 leaves the **right winner's** pair. A resume then skips Step 5 and its health check. Tell Beta this openly.
  2. A child that outlives a killed parent can still overwrite a model file. Step 6 refuses it by hash if the sidecar holds `step5_identity`, which WATCHER's runs request.
  3. After a stop no model is canonical until Step 5 reruns. That is already so once the first child starts.
  4. A failed read of one family's sidecar for its score can still change the winner (`:450`; 48 cases in D2). The build should make it stop the run: about 3 lines, not in the prototype.
- *Risk:* `scripts/diagnostics/e2e_step5_shim.py:394-397` reads the canonical sidecar after each child and would report a failure. It must read the child's path instead, a few lines. The walk-forward driver uses this file, so its self-test must be rerun.

**E. Cheapest.** The parent renames the sidecar away as its first act after the child exits. This fixes both of Beta's cases and the dead-WATCHER case, with no shim change. A kill just after a child exits still strands the pair (reproduced). In the two scenario groups run, 121 of 9,063 cases remain. Beta would have grounds to object again, with no round left.

**Hash rule (`CLAUDE.md` section 1, rule 9).** D closes the sidecar half of survey B15: the sidecar is checked by hash when it is published. B would be the start of C2. They do not conflict: D now, B later as stage H2 on row B35.

## 4. Recommendation: option D, hardened as in D2

1. It removes the cause. Nothing untrue is ever in the canonical place, so no reader needs a new check.
2. It stays in Step 5. It does not wait for B109 or touch WATCHER.
3. It meets Beta's request: "or rerun compare" is what happens.
4. It does not depend on an `incomplete` field, which Beta warned cannot cover a stop before that field is written.

**Prototype results**

| Check | Result |
|---|---|
| Three suites on R2 unchanged | 110 of 110 pass |
| Same suites on D2, old stubs adapted by a one-line shim | 103 of 110 pass |
| The 7 failures | All "did not raise": the test injects its fault in a copy or delete call that D2 no longer makes. They need rewriting, not deleting |
| One real fault-free compare run (CPU, 2 trials), R2 and **D** | Both exit 0 with neural_net as winner; sidecar and checkpoint match their recorded hashes. catboost exited 1 in both; I did not look into why |
| Real compare run on **D2** | Not run |

The neural_net scores differ (-0.027 and -0.039). The round 2 reply already records that neural_net varies between runs.

## 5. Tests and mutants the build needs

**Tests**
1. Beta's three: a stop before the first record, a stop after an earlier child's record, and a completed control. Each goes through WATCHER's real freshness check and Step 6's file checks.
2. A kill as a child exits, for each family, failed and successful.
3. WATCHER killed while a child finishes, with real processes (`pipe_probe.py`).
4. No canonical sidecar exists at any moment while children run.
5. Publication: wrong sha256 refused; full disk leaves no cut-off sidecar; `EIO` on `stat` and on `open` is an error (Q6).
6. The path variable without `S88_COMPARE_MODELS_CHILD` is ignored, so single-model runs are unchanged.
7. A child that writes the canonical sidecar anyway stops the run.
8. The fault harness, full sweep, with the new check.

**Mutants, each to be killed:** one sidecar writer ignores the variable (three mutants); the variable is honoured outside compare mode; the sidecar is published before the model files; the hash check is dropped; a plain copy replaces `.tmp` + replace; the look-up goes back to `os.path.exists`; the baseline is put back without the checked publication; the first clear is dropped.

**Stub children to change:** `test_b94_pair_restore`, `test_b94_compare_failure_paths`, `test_r19_score_carryover`, `test_ch14_diag_wave1`, `test_ch14_diag_wave2`, `test_benching_switch`, `test_r16_holdout_window`, `test_flag_model_binding`, `test_step5_old_vmap_guard`. The last six were found by reading and not run on the prototype; check each. Also rerun `test_ch14_diag_land_defaults.py` and `test_s115_step5_split_seed.py`, which use the shim.

## 6. What should ride in the same round

| Item | Same round? | Why |
|---|---|---|
| Q6 | **Yes** | Same lines as D. It also removes the 38 missing-model cases of open item 1 |
| Q5, the three tests Beta named | **Yes** | Tests only. Adapt them to D |
| Q2, `--regrade` | **Yes** (owner question 2) | About one line in a read-only report; a failing test already exists (`test_s231a_attack3.py:170`) |
| Q2, `compare_step5.py` | **No** | An archived tool of a finished rerun. Beta says "when it is next used". Note it on row B23 |
| The child's last error lines | **No** | The owner ruled: after this package lands |

Because the next round is the last, an agent that did not write the build should attack it before it goes to Beta.

## 7. Owner decisions

**Question 1. How should a stopped Step 5 be kept from handing the wrong model to Step 6?**
- (a) Step 5 keeps each family's sidecar in that family's own folder until the winner is chosen (option D). **Recommended:** it removes the cause and leaves WATCHER alone.
- (b) WATCHER asks for proof before it skips Step 5 (option B). It leaves a direct start at Step 6 open.
- (c) The six-line version (option E). It leaves a small gap that Beta can object to.

**Question 2. May the one-line `--regrade` fix, which stops it counting stopped runs, go into this package although it adds an eighth reviewed file?**
- Yes. **Recommended:** round 2 made this visible, and the test exists.
- No: it goes to row B23 as its own small change.

WATCHER's hash check (option B) needs no decision now. It is already planned as H2 on row B35.

## 8. Limits and evidence

- Step 6 was tested up to the model loader. No pool was made. No GPU, rig or pipeline was used.
- Not run on the prototypes: the long Chapter 14 proof, the walk-forward self-test, and the six other stub suites.
- Importing the staged round 2 tree for the real fits probably wrote some `__pycache__` files there. They are git-ignored; its `git status` still shows the same 9 entries. I left them.
- Probes are in `probe_s237a/` and prototypes in `probe_s237a/code/` (`mpo_d.py`, `mpo_d2.py`, `mpo_e.py`; the two `make_option_*.py` scripts rebuild D and D2). Logs are in `probe_s237a/logs/`; `.log` files are git-ignored, so `SHA256SUMS_s237a` lists every file.
