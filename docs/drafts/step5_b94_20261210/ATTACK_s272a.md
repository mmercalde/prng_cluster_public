# s272a: attack on the B94 package (option D + regrade fix, s253a), 2026-12-11

**Ready for Beta round 3: yes, after the reply text is corrected in three places (section 7).** No code change is needed to send it.

- I found no stop, crash or restart of a single Step 5 run that leaves a wrong family's or an old run's pair in place with exit 0.
- **One break with exit 0 (theoretical).** A left-over child of a dead run can get its model file published under the new run's sidecar. Step 6 refuses that pair by hash, because WATCHER's runs record `step5_identity` for all four families.
- **The draft reply is wrong on that last point.** It says only neural_net's sidecar holds the hash. The builder's probe left out `--diagnostics-level full`, which WATCHER always passes.

Nothing here measures hit rate. Nothing was committed, pushed or launched. No GPU, rig or network was used.

## Prior record

**Searches run** (main `336063b`):
- `/bin/grep -rlE "B94|step5_identity|left-over child|late child|outlives"` over `docs/PROJECT_FILE_CATALOG.md`, `TODO_CONSOLIDATED.md`, `BACKLOG.md`, `LEADS.md`, `TB_RULING_*` (covers the requests), `PROPOSAL_*`, `CHAPTER_*`, `*_AUDIT.md`, `docs/exchange/`: 14 files. Read: Beta's B94 round 2 review, the B94 and Step 5 to-do lines and `DEFERRED.md`. The other exchange files were not opened.
- `grep "07:10"` in `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt`.
- The builder's and designer's own searches are in `DRAFT_R3_REPLY_s253a.md` and `DESIGN_Q4_s237a.md`.

| Document | What it settles |
|---|---|
| `docs/exchange/from_beta/X-B94-COMPARE_R2_BETA_REVIEW.md` | Q4 LIVE, Q6 THEORETICAL |
| Owner ruling file above, `:282-288` | Build option D with the regrade fix, attack it, then Beta's last round |
| `docs/drafts/hash_policy_v1/SURVEY_FILE_HASH_20261202.md:324` (B15), to-do row B35 | Model files copied without a hash check: open |
| `docs/exchange/DEFERRED.md:37`, `:45` | R1 Q8 and R2 Q6, theoretical |
| To-do rows B94 (`:306`), B136 (`:348`) | This package; exit 0 when every family fails |

| Item in this report | Label |
|---|---|
| Left-over child overwrites a model file after publication | ALREADY RECORDED (design "leaves" 2, reply limit 2) |
| The same before the archive step, so the run itself publishes the mixed pair (A1) | NEW |
| Two overlapping runs: the older one removes the newer one's sidecar (A2) | NEW |
| Why the trees had no `step5_identity` (B) | NEW |
| `--regrade` gives a stopped run's report to the run before it (C) | NEW |
| Model files not hash-checked when copied | ALREADY RECORDED (survey B15) |

No CHANGES A RULING item. **Not searched:** the host, ser8, the private repository, the rigs.

## 1. Package check

- `package_s253a.diff` and all 73 files match `SHA256SUMS_s253a`.
- It applies cleanly to `336063b` (`git apply --check` exit 0; whitespace warnings only).

Line numbers below are `meta_prediction_optimizer_anti_overfit.py` with the package applied, unless another file is named.

## 2. Target A: wrong files with exit 0

### The changed judge: sound

I reran the full sweep with the original judge rule.

| | Result |
|---|---|
| Cases | 51,174, the builder's number |
| The five rows of the design's table | 0 under the old rule too |
| Cases the changed rule hides | 1,846 |
| What they are | All are stops in "saving the model files before the neural_net child", with no child run yet and the error named in the summary |

In 336 of the 1,846 the canonical sidecar is still there, because the stop came before it was cleared. None was flagged as a wrong pair. The reply should give the number 1,846.

### A1. A left-over child, before the archive step (theoretical)

1. Run A's parent is killed while its xgboost child is fitting. The child lives on.
2. Run B starts. B's own xgboost child writes its model and its sidecar and exits 0.
3. A's child now writes `models/reinforcement/best_model.json`.
4. B's parent archives that file as its own (`:513`), chooses xgboost and publishes (`:616-630`).

| A's child writes | Sidecar has `step5_identity` | Step 5 exit | On disk | Step 6 |
|---|---|---|---|---|
| Before B's xgboost child | either | 0 | B's pair | loads, correct |
| Between B's child and the archive | yes | **0** | B's sidecar, **A's model** | refuses |
| Same | no | **0** | B's sidecar, **A's model** | **loads A's model** |
| After the publication | yes | 0 | B's sidecar, A's model | refuses |
| Same | no | 0 | B's sidecar, A's model | **loads A's model** |

- The reply's limit 2 covers only the last two rows. In rows 2 and 3 Step 5 itself reports success on a mixed pair.
- **Round 2 was worse:** the late child replaced model and sidecar together, so Step 6 loaded run A's pair in all four late cases, identity or not.
- **How likely:** one WATCHER does not start B while A's child lives. The child holds WATCHER's output pipe, so the read loop waits for it (`agents/watcher_agent.py:3783-3785`), and a timeout kills the whole group (`:3775-3778`). Both by reading. It needs WATCHER itself to die and be started again, or a start by hand.
- **Optional fix, about 5 lines:** after archiving a successful child, compare the archived model's sha256 with the sidecar's `step5_identity.checkpoint_sha256` and stop if they differ. It would close rows 2 and 3 only where the identity exists. It belongs to survey B15.

### A2. Two whole runs overlap (theoretical, safe side)

WATCHER dies, Step 5 run A lives on, and run B starts and finishes while one of A's children is still running. B exits 0 with the right pair. A's parent then finds B's sidecar, moves it to `unexpected_canonical_sidecar.json` and stops (`:493-502`). **B's good result is no longer canonical although B exited 0.** Step 6 refuses and the bytes are kept. Round 2's code replaced B's pair with A's. B needs to finish four fits during one of A's, so this is unlikely.

### What held

- **Restarts:** run 1 interrupted at each of 47 file moves, then run 2 with a clean run, a failed winner, all failed, or `--step2-apply on` with a failure; each with a later run id and with the same one. No wrong or mixed pair. With the same run id, run 2 refuses in 44 of 48 cases. On round 2's code the same test fails.
- **Children that exit 0 without a sidecar, with a cut-off one, or after deleting model files:** 20,699 fault cases, no wrong pair. One oddity: if the *only* successful child leaves a cut-off sidecar, it is published with exit 0 (the score fallback, `:598-611`). Round 2 does the same. Step 5's writers cannot exit 0 that way as far as I can read.

## 3. Target B: why the trees had no `step5_identity`

**Cause.** A tree sidecar gets the block only if a tree report was written first (`:3728-3729`, flag set at `:3595`). That report is written only with `--diagnostics-level full` (`:3550-3553`, `:3564`). neural_net needs only `--enable-diagnostics` (`:3436`). The builder's probe passed `--enable-diagnostics` alone.

**WATCHER passes the level.** `agent_manifests/reinforcement.json:202` sets `full`, and WATCHER sets the run id itself (`agents/watcher_agent.py:2656-2659`).

| Evidence | Trees with the block |
|---|---|
| The builder's probe plus `--diagnostics-level full` (real CPU fits, synthetic rows) | lightgbm and xgboost yes. catboost exited 1: no CUDA |
| The five real compare runs under `~/run06r*`, 6 to 8 December (only this key was read) | all four families, 5 of 5 |

**Concrete failing case.** Take the real xgboost sidecar of my run and put other bytes in `best_model.json`. Step 6's real constructor, with a stub loader, refuses it (`_CheckpointIdentityRefusal`). Remove the block, as in a run without level `full`, and it loads the wrong file.

**Who is exposed:** a run by hand without `--diagnostics-level full`, or a run whose tree report failed (`:3596-3597` logs a warning and goes on).

**Option D or round 2?** Option D is better. A late child no longer brings its own sidecar, so the hash check can catch it.

## 4. Target C: `--regrade`

The fix does not publish or grade another family's pair; it only reads. It does what it says: a stopped run is not counted.

**Side effect (minor).** The stopped run's reports are now matched to the finished run *before* it, if that is within 6 hours (`training_health_check.py:1889-1896`). Example: run X 10:00 finished, catboost won; run Y 11:00 stopped; a neural_net report archived at 11:30.

| | Matched run | Graded model is the winner |
|---|---|---|
| Y stopped | **X** | False |
| Y finished | Y | True |

Main should behave the same way, because a stopped run writes no summary there (by reading). It can put a wrong row in an offline report. It changes no grade, gate or model. The reply says such a run is "not matched to later reports", which is true but leaves this out.

## 5. Targets D, E and F

**D. Single-model runs: nothing found.**
- Option D adds only the sidecar path to this route (`:1750`, `:3833`, `:3917`), and the path variable counts only together with `S88_COMPARE_MODELS_CHILD` (`:216`). The mutant without that condition is killed.
- The neural-net refusal changes (`:3339-3420`) are from rounds 1 and 2 and were reviewed there.
- `test_s115_step5_split_seed.py` runs real single fits and passes. I did not run `test_ch14_diag_land_defaults.py`.

**E. The 12 red cases: the builder's reasons are true.** I changed only the stubs and the removed helper's name in a copy and ran it: 25 pass, 6 fail.

| Cases | In my copy | Verdict |
|---|---|---|
| `:84`, `:153` (2), `:221` | pass | old stub |
| `:237` (2) | pass | removed helper; a damaged archive is now refused. I changed the expected result to "refuses" |
| `:228` | red | real known loss: another process's sidecar is not kept |
| `:277` | red | open item R1 Q8 |
| `:292` (3), `:312` | red | open items N2, N3 |

No break is hidden behind a label.

**F. The two red gates.**
- `test_snapshot_detects_a_write` is red on a clean clone of main, with the same error: `git status` in a folder that is not a repository (`tests/test_benching_switch.py:115`). Confirmed.
- **W11 is not shown red on main.** It reads `~/skipsw_run_thr3030`, which exists here, so it would run. With that path pointed at nothing, main and the package give the same red precondition line (`scripts/diagnostics/e2e_walk_forward_selftest.py:552-554`), and that file is identical in both. So the red comes from switching it off. Its real result with this package is **unknown**. The landing proof should run it, because the tree it builds contains the changed shim.

## 6. Target G, mutants, and target H, suites

**17 new mutants: 10 killed, 7 survive. The control is green.**

| Survivor | Matters? |
|---|---|
| Y7: no winner, and the baseline sidecar is looked up again with `os.path.exists` (`:636`) | **Yes, a small test gap.** This is the Q6 fault in the no-winner branch. The code is right, and the sweep covers it, but no regular test would notice it coming back |
| Y6: no winner, no baseline: the clear is dropped (`:639`) | Slightly: another process's sidecar would stay |
| Y2: a permission error answers "no" in `_b94_there` (`:88-95`) | Slightly: only EIO is tested |
| Y4, Y10, Y11, Y14 | No change in the files left behind that I could find |

**Suites on the applied tree, one after another:**

| Suite | Result |
|---|---|
| The three B94 suites | 200 passed |
| `test_r19_score_carryover`, `test_r16_holdout_window` | 30 passed |
| `test_flag_model_binding` | 60 passed |
| `test_step5_old_vmap_guard` | 33 passed |
| `test_ch14_diag_wave1`, `test_ch14_diag_wave2` | 74 passed |
| `test_benching_switch` | 29 passed, 1 failed (target F) |
| `test_s115_step5_split_seed` | 10 passed, its thread pool capped at 2 from outside |

Not run by me: the long `test_ch14_diag_land_defaults.py` and the walk-forward self-test.

**Processes:** peak 5 of my Python processes, sampled every 0.5 s (limit 8). Every suite and sweep ran alone; the three sweep shards ran together as one batch.

## 7. What to change in the reply before sending

1. **Limit 2, the fact.** Replace "only neural_net's sidecar held it ..." with: "With WATCHER's settings (`--diagnostics-level full`) all four families record it: five of five real compare runs of 6 to 8 December. Our probe had left that flag out. A run by hand without it has no such check for the trees."
2. **Limit 2, the scope.** Add: "If the left-over child writes between the new child's exit and the archive step, the new run itself publishes the mixed pair and exits 0. Step 6 refuses it by the same hash." Add A2 in one sentence.
3. **The judge.** State the number of cases it no longer flags (1,846), that all precede the first child, and that the five rows are 0 with the old rule as well.

Also correct `READY_s253a.md` section 5 (last bullet), and fill the attack gap with this result. Optional: one test for Y7, and one sentence on section 4's side effect.

**Evidence** is in `probe_s272a/`. `test_attack4_s272a.py` needs `S272_REPO=<tree>`. It has two red cases on purpose: rows 3 and 5 of the A1 table.
