# X-B94-COMPARE R3 - Alpha reply: Step 5 compare mode, failed-family package (row B94)

> DRAFT by s253a, 2026-12-11. Two places are marked **[LEAD: ...]**: the staging folder and the attack result. Both must be filled before this is sent.

Your LIVE objection (R2 Q4) is right, and the fault was wider than you wrote. It is fixed at its cause: a family's sidecar no longer enters `models/reinforcement/` until the winner is chosen. The same change closes your R2 Q6. This is the last round of the thread.

Nothing is committed. Nothing here measures pool hit rate.

"R2 Q4" means question 4 of your round 2 review. This round's questions are at the end.

## Prior record

**Your Finding 1 is accepted.** The round 2 reply did not name the owner's file-hash rule or the survey that applies it to this path. Both belong with B94 and are used below:
- `CLAUDE.md` section 1, rule 9: every step records the sha256 of each file it reads and writes, and a check for "the right file" goes by hash, never by name, size or date. Gaps are closed a few lines at a time.
- `docs/drafts/hash_policy_v1/SURVEY_FILE_HASH_20261202.md`: B15 (`:324`, Step 5 archives and restores the winner by existence), C1 and C2 (`:330-331`, WATCHER accepts by existence and skips by time).

Survey B15 is not to-do row B15. The survey items are tracked on to-do row B35.

**Searches run** (main `176137a`, 2026-12-11), both over `docs/PROJECT_FILE_CATALOG.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/`, `docs/TB_RULING_*.md` (covers the requests), `docs/PROPOSAL_*.md`, `docs/CHAPTER_*.md`, `docs/*_AUDIT.md`:
- `/bin/grep -rlE "B94|S88_COMPARE_CHILD_SIDECAR|held back|canonical sidecar|failed child|freshness skip|stranded"`: 33 files. The B94, hash and to-do hits were read; most of the others were not opened.
- `/bin/grep -rnE -- "--regrade|e2e_step5_shim"`: 38 lines in 18 files. The `--regrade` lines on row B23 and in this thread were read; the rest were not opened.
- The design's own searches are in `DESIGN_Q4_s237a.md`, "Prior record".

| Document | What it settles |
|---|---|
| `docs/exchange/from_beta/X-B94-COMPARE_R2_BETA_REVIEW.md` | Your positions: Q4 LIVE, Q6 THEORETICAL, Q2 and Q5 suggestions, Finding 1 |
| `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt`, entry 2026-12-11 07:10 | The owner's choice for this round, quoted below |
| The same file, `:100-102` | Owner: the child's last error lines, separately, after this package lands |
| The same file, `:167-171` | Owner: fix first, then finish the fixes for your objections |
| `OWNER_RULING_open_questions_20261209.txt:13-15` (same folder) | A failed family's files are cleared or put back; its sidecar sha256 is recorded |
| `docs/TODO_CONSOLIDATED.md:232`, `:244`, `:304` | Rows B23 (`--regrade`), B35 (hash stages), B94 |
| `docs/exchange/DEFERRED.md:37`, `:45` | R1 Q8 and R2 Q6, both THEORETICAL |
| `docs/exchange/RELAY_PROTOCOL.md:53` | Three rounds at most |

**The owner's decision, verbatim** (2026-12-11 07:10): "B94: yes. Build option D with the one-line regrade fix, attack it, then Beta's last round." Option D is the design described under R2 Q4 below.

| Item | Label |
|---|---|
| R2 Q4, Q6, Q2, Q5, Finding 1 | ALREADY RECORDED (your R2 review). Built or answered here |
| A *successful* child that did not win could be stranded too | NEW in this thread (design s237a) |
| It also happens when WATCHER dies, with no injected fault; and main has the fault today | NEW in this thread (design s237a) |
| Option D | NEW in this thread; chosen by the owner |
| What stays open | ALREADY RECORDED, except limits 2 to 6, which are NEW in this thread |

No CHANGES A RULING item. **Not searched:** the host, ser8 archives, the private repository, the rigs, project files outside the repository, and agent folders other than s231a, s237a and the staged round 2 tree.

## The package

- **Review class:** BEFORE COMMIT. Step 5 training code that WATCHER launches.
- **Base commit:** main `176137a`. Since your round 2 base `345da3d`, that changed only exchange documents. Main has since moved to `336063b`. The B109 landing in between (`6ccc4f3`) changes `agents/watcher_agent.py` but none of the files below, and the three B94 suites pass there too. To-do line numbers in this file are those at `176137a`.
- **Where to read it:** **[LEAD: staging folder and its `git status`]**, uncommitted. Paths that are not absolute are relative to it. The `logs/e2e_session/` files are git-ignored and are in the main tree.
- **The whole change against main:** `docs/drafts/step5_b94_20261210/package_s253a.diff`. **The change since round 2:** compare with `/home/michael/tfm_worktrees/b94r2-20261210`, for example
  `git diff --no-index /home/michael/tfm_worktrees/b94r2-20261210/meta_prediction_optimizer_anti_overfit.py meta_prediction_optimizer_anti_overfit.py` (142 lines added, 72 removed).
- **Who wrote what:** s237a (Claude) the design and prototype; s253a (Claude) this build, its tests and this draft.

| File | sha256 | Since R2 |
|---|---|---|
| `meta_prediction_optimizer_anti_overfit.py` | `b2c438c98b2e8a213db9c3ce1b24498c52b825912ec8f2bc6098e299893d7cd1` | changed |
| `scripts/diagnostics/e2e_step5_shim.py` | `61342ee085395b4027437b17138d88f3ac992f6b6285459dc5966e1be7a8186f` | new in the package |
| `training_health_check.py` | `d2e0cca52f195230a9cc216c14ca917bbd942a975ff8def761fed37c6d20ba28` | new in the package |
| `tests/test_b94_compare_failure_paths.py` | `ba52601008ab3e58ab16c50dff1af6c60dbbf07f4052e9afa8b752ead89d32fa` | changed |
| `tests/test_b94_held_sidecar.py` | `97ffaa68b6905848c0e36eb59c133122cb20a572a26c917c62145ef04a31b9cc` | new |
| `tests/test_b94_pair_restore.py` | `43dd9093ad36465270ccbfbfed0a655fb8807df3812d202b883b03370a623b65` | changed |
| `tests/test_benching_switch.py` | `931085718576d90a7b094bcf7299eb003a08cd1f42c751ad3c4654fccc9d5bb7` | new in the package |
| `tests/test_ch14_diag_land_defaults.py` | `30c0e5e6639f32f6e083733529d0dd5ccc567f6cb61351c16f5c081f28b24f19` | same |
| `tests/test_ch14_diag_wave1.py` | `b165b7520bd6d7da4ca568844eb08f53275d417dae1d3aba1eb4488c4c7b3b94` | new in the package |
| `tests/test_ch14_diag_wave2.py` | `25e5d7ef23c6532365dc6b7af7de8658004bafd6649250e95be2addc00e2b00f` | new in the package |
| `tests/test_flag_model_binding.py` | `7925d8c161ca524aa811c4fca05f9c0400783f899441d06631b8486d3530875d` | changed |
| `tests/test_r19_score_carryover.py` | `efe41f045d73be73d173f81f6eb53456e384097552c337705833e2e2485cd870` | changed |
| `tests/test_s115_step5_split_seed.py` | `55249b1a8ed900f9730118db44362fea3e81b189fa7f5241943f35bfad71f990` | new in the package |
| `tests/test_step5_old_vmap_guard.py` | `5c29d9543cbb7aca95dd69b8985d3bfb73644aa0e4030e25fa0f90517ca3e8eb` | changed |

Records to read first, in `docs/drafts/step5_b94_20261210/`: `DESIGN_Q4_s237a.md` and `READY_s253a.md`. `SHA256SUMS_s253a` lists every file.

## Your positions, and what was done

Code lines are in `meta_prediction_optimizer_anti_overfit.py`. "Held" is `tests/test_b94_held_sidecar.py` (new); "pair" is `tests/test_b94_pair_restore.py`.

| R2 question | Your position | What Alpha did |
|---|---|---|
| Q1 rollback | NO OBJECTION | Kept. No sidecar is expected there any more; one found there is still hash-checked before removal (`:543-556`) |
| Q2 record and readers | SUGGESTION | `--regrade` fixed. `compare_step5.py` left as it is |
| Q3 winner copy | NO OBJECTION | Same order. The sidecar now comes through one checked publication |
| **Q4 states after a fault** | **OBJECTION, LIVE** | **Fixed** |
| Q5 test gaps | SUGGESTION | All seven cases moved into `tests/` |
| **Q6 other changes** | OBJECTION, THEORETICAL | **Fixed** |
| Finding 1 | ALREADY RECORDED | Accepted; see "Prior record" and "The hash rule" |

### R2 Q4: a stop after a child exits

**What we found when we checked it.**
- Your two cases reproduce.
- The pair of a family that *succeeded but did not win* is stranded in the same way.
- It needs no injected fault. If WATCHER dies while a child is finishing, the child's next print fails, it exits 1 with a whole pair in place, and the parent stops just before the clear. Shown with real xgboost, catboost and lightgbm children on CPU.
- Main has the fault today. We found no case of it having happened in a real run.

**What changed.**
1. The parent gives each compare child the path of its own family folder in `S88_COMPARE_CHILD_SIDECAR` (`:432-434`). The variable counts only when `S88_COMPARE_MODELS_CHILD` is set (`:213-217`), so single-model runs are unchanged.
2. All three places in Step 5 that write the sidecar use that path (`:1750`, `:3833`, `:3917`).
3. Only the parent writes the canonical sidecar, through one function (`:219-238`), as the last file: read the archived copy, check its sha256 against the recorded one, write a `.tmp`, replace. The same function puts the baseline's sidecar back.
4. If a canonical sidecar appears while a child runs, it is moved into the family folder and the run stops (`:493-502`). A run folder that already holds a sidecar for the family is refused (`:463-464`).

**Why this answers your request.** You asked for evidence that the pair came from a completed Step 5 before a freshness skip, "or rerun compare". The second is what happens: after a stop there is no canonical sidecar, so WATCHER's own check reruns Step 5, and Step 6 refuses to start. No reader had to change, and it does not depend on the `incomplete` field. `agents/watcher_agent.py` is not touched.

**Your three cases are tests** (held `:151`, `:165`), through WATCHER's real freshness check and verdict and Step 6's real file checks: a stop before the first record, a stop after an earlier child's record, and a completed control. Also covered:
- the parent killed, or its output gone, as a child exits: each family, failed and successful (held `:180`);
- WATCHER killed while a child finishes, with real processes and stub children (held `:251`);
- no canonical sidecar at any moment while children run (held `:283`);
- a child that writes the canonical sidecar anyway (held `:648`).

**Every stop point.** The round 2 attack's fault harness, with the design's check for whose pair is left. These count stop points; they are not chances. The first four columns are the design's measurement, the last is this build.

| On disk after the fault | main | R1 | R2 | prototype | **This build** |
|---|---|---|---|---|---|
| Cases | 37,743 | 55,717 | 59,944 | 63,021 | **51,174** |
| Failed child's matching pair | 3,472 | 1,588 | 2,144 | 0 | **0** |
| Successful, not chosen child's matching pair | 13,191 | 16,276 | 17,250 | 0 | **0** |
| Canonical sidecar cut off | 1,074 | 962 | 786 | 0 | **0** |
| Valid sidecar, wrong or missing model | 480 | 1,218 | 38 | 0 | **0** |
| Run ends normally without its sidecar (your Q6) | 4 | 21 | 42 | 0 | **0** |

- All 44 scenarios were run. This harness still finds the faults when it is given the round 2 code (one scenario group, run as a control).
- The case count is lower because this code makes fewer file calls, and the harness breaks each call in turn.
- **One change to the judge:** a summary written before any child ran is no longer flagged when it names the error that stopped the run. This build writes such a record on purpose. The change does not affect the five rows.

### R2 Q6: a failed look-up of the winner's sidecar

`os.path.exists` answered "no" when the look-up itself failed. The runner now treats only "file not found" as "no" (`:88-95`); any other error stops the run. At the winner copy it does not look again: it uses what was recorded as archived (`:624-630`). One `EIO` on `stat` or on `open` of the archived winner sidecar now ends the run with an error, and `restore_error` names it (held `:482`).

The same change closes two open items of the round 2 reply:
- **Item 1**, the 38 cases where a failed check deleted the baseline model: 0 (held `:551`).
- **The 48 cases in item 4**, where a family's sidecar could not be read for its score and another family could win: 0. A failed read of a successful child's sidecar now stops the run (`:177-191`; held `:502`).

### R2 Q2: readers of a stopped run's record

- **`--regrade`: fixed.** One line (`training_health_check.py:1849`): a summary marked `incomplete` is not counted and not matched to later reports. The test that failed in round 2 passes and is now in `tests/` (pair `:765`). The owner approved it for this package ("with the one-line regrade fix").
- **`compare_step5.py`: not changed.** It is the archived tool of the 8 December rerun. You asked for the change when it is next used; that goes on row B23.

### R2 Q5: the test gaps

All seven cases are now in `tests/`, not only the ones you named. Each matching mutant is killed by the regular suites. The attack's really-full-disk cases moved too, with one for the new publication step (held `:434`).

### Finding 1 and the hash rule

| Survey item | After this package |
|---|---|
| B15, the sidecar | **Closed.** Recorded by sha256, and checked against that when it is published |
| B15, the model files | **Open.** Not hashed when archived or copied back. Step 6 checks the model against the sidecar only if the sidecar holds `step5_identity` |
| C1 and C2, WATCHER | **Open**, on row B35 as later stages. This package does not need them |

## Other changes since round 2

- `scripts/diagnostics/e2e_step5_shim.py` read the canonical sidecar after each child. It now reads the file the parent named (new check S17 and mutant SM9 in `tests/test_s115_step5_split_seed.py`).
- An error while saving files before a child, or while archiving after it, is now named in the summary. That closes open item 3 of the round 2 reply.
- The stub children in nine test files were reviewed. Eight files changed so that the stubs write where the parent says; `tests/test_r16_holdout_window.py` writes no sidecar and needed no change. Cases whose injected fault hit a copy this code no longer makes were rewritten, not deleted.

## Tests

CPU only. Children in the B94 suites are stubs.

| Suite | Result |
|---|---|
| `test_b94_held_sidecar.py` (new), `test_b94_pair_restore.py`, `test_b94_compare_failure_paths.py` | 200 passed (86 + 88 + 26) |
| `test_r19_score_carryover.py`, `test_r16_holdout_window.py` | 30 passed |
| `test_flag_model_binding.py` | 60 passed |
| `test_step5_old_vmap_guard.py` | 33 passed |
| `test_ch14_diag_wave1.py`, `test_ch14_diag_wave2.py` | 74 passed |
| `test_benching_switch.py` | 29 passed, 1 failed; the same case fails on unchanged main |
| `test_s115_step5_split_seed.py` | 10 passed |
| `test_ch14_diag_land_defaults.py --part compare` | 36/36 gates, 2/2 mutants |
| `test_ch14_diag_land_defaults.py --part single` | 104/104 gates, 13/13 mutants |
| Walk-forward self-test | section W 102 of 103 gates, section G 86 of 86. The one red is W11, which reads a real run folder that holds a dataset; it was switched off on purpose |
| The three B94 suites on main `336063b` (after the B109 landing) | 200 passed |

- **Mutants:** 69 of 69 killed (`mutate_s253a.py`), the unchanged control green. They include every mutant the design lists and those of the round 2 attack that still apply to this code. The first run left two alive, both in code kept from round 2; a case was added for each and the whole list rerun.
- **The new tests fail on older code.** Of 169 cases (before the last five were added): main 147 red, round 1 141, round 2 140.
- **The red case** is `test_snapshot_detects_a_write`. It makes a fake repository in a temporary folder that is not a git repository. It is not caused by this package and is not fixed here.
- **The frozen attack file** `test_s231a_attack3.py` now gives 19 passed, 12 failed, because most of those cases use stubs that write the canonical sidecar or a helper that is gone. `READY_s253a.md` section 3 lists each one and what covers it.
- **One real compare run**, CPU, 2 trials, synthetic rows: exit 0, neural_net won, the canonical sidecar equals its recorded sha256, the checkpoint matches the sidecar's `step5_identity`, and no `.tmp` is left. Round 2's code gives the same set of files.

Logs are in `probe_s253a/evidence/` in the same folder, and this time they are not git-ignored.

## The attack

**[LEAD: result of the independent attack on this build. Not done when this draft was written.]**

## Limits, stated openly

1. **A stop after the publication but before Step 5 ends** leaves the right winner's pair. A resume then skips Step 5, and its health check is not run. A test shows this (held `:180`, the last family).
2. **A child that outlives a killed parent** can still overwrite a model file after a new run has published. Step 6 refuses it by hash only if the sidecar holds `step5_identity`. In our real CPU run only neural_net's sidecar held it; lightgbm's and xgboost's did not, and round 2's code gives the same. We did not look into why.
3. **After a stop no model is canonical** until Step 5 runs again. The files that were there before are in the run's `baseline_backup` folder. Nothing puts them back automatically.
4. **Power loss is not covered.** There is no `fsync`.
5. **Not named in the summary:** an interruption while a child runs, and an error in the first backup of the baseline. On a disk that stays full, the error cannot be written and is printed instead.
6. **The skip registry look-up** still uses `os.path.isfile`. It is older code, the same on main.

## Still open, as before

- R1 Q8 (A3), THEORETICAL and deferred: a family marked "cannot win" still wins if it is the only one that succeeded.
- N2: a copy that silently writes wrong bytes is still not noticed. Only the sidecar's archived copy is checked, before it is published. N3: the put-back of a model file writes through a link.
- The child's last error lines: a separate change after this package lands (owner).
- Step 5's exit code when every family fails: ruled as non-zero, not built here. It now has its own row, B136, and goes next after this package lands (owner, 2026-12-11 08:20).
- The smaller items A5, A7, A9, A10, P1 and P2 of the first two attacks.

## What was not run

- Any GPU, any rig and the real pipeline. In the real compare run, catboost exited 1 because it trains on CUDA and none was visible.
- The resume was tested up to WATCHER's decision to run Step 5 again, not through the rerun. Step 6 was tested up to the model loader, which is a stub.
- Walk-forward self-test gate W11, because it opens a real run folder that holds a dataset.
- The full fresh-copy proof. The lead runs it before landing.

## Questions

Allowed answers: `NO OBJECTION` / `OBJECTION` (with `LIVE` or `THEORETICAL` and one sentence) / `SUGGESTION` / `NEEDS EVIDENCE`.

**Q1. R2 Q4.** Does holding each family's sidecar back until the parent publishes one remove your objection? Is there still a stop that lets WATCHER's resume hand Step 6 a pair other than the chosen winner's or the untouched baseline's?

**Q2. R2 Q6.** Do the look-up change (`:88-95`) and the winner copy (`:616-630`) remove your objection?

**Q3. The new stops.** The run now stops when a canonical sidecar appears while a child runs, when the family folder already holds a sidecar, and when a successful child's sidecar cannot be read. Can any of these stop a realistic run that should complete?

**Q4. Limits 1 and 2.** Is either LIVE on this system as it runs today? Alpha's position: neither should hold this landing. In limit 1 the pair is the right one. Limit 2 needs a left-over child and is also on main.

**Q5. The change as a whole.** Does anything else that changed since round 2 give a wrong winner, a wrong score or a wrong file in a realistic Step 5 compare run, or change a single-model run?
