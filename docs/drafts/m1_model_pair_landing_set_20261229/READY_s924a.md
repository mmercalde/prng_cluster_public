# READY s924a: item 26, the judged model beside a refit on all draws, off

Base: 9691f25 (first command `git rev-parse --short=7 HEAD` printed `9691f25`). Main at launch: 9691f25.
Inputs: `~/s924a_inputs`, `sha256sum -c --quiet SHA256SUMS_lead` printed nothing, exit 0 (all good).
Proof and scratch folders: `/tmp/s924a_trees.Fyzn8M` (archive trees `base`, `new`, `redtest`, `fresh`, `gitstatus`, the five planted-fault trees `F1_...` to `F5_...`, `plant.py`). See "Folders to remove" at the end: the safety check refused my first `rm -rf` on a variable path, so I left the removal to you with the literal name. Pytest's own temp folders are under `/tmp/pytest-of-michael/`.
Size: 65 program lines in Python (63 in `agents/retrain_check.py`, 2 in `agents/retrain_swap.py`; 13 lines of `retrain_check.py` replaced) plus 3 in `watcher_policies.json`. That is under 110.

## Prior record

Searches run, in this worktree on 9691f25 (output in `logs/prior_record_searches.log`):
- `grep -nEi "refit|judged (model|reference)|train\(0\)|all draws" docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/PROJECT_FILE_CATALOG.md`
- `grep -lEi "refit|judged reference|refit_on_all_draws" docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md`. The only hit is `docs/CHAPTER_6_ANTI_OVERFIT_TRAINING.md`, which is about Step 5's own refit and not this.
- `grep -rlEi "refit|train\(0\)|judged reference" docs/exchange/`. The hits use "refitted" in the sense of a rework round; none is about this subject.
- I read `agents/retrain_check.py` whole. I read `docs/drafts/m1_item26_landing_set_s851a/records/way_for_real_draws_s847a.diff` lines 515-640 (its `train(leave_out)`, `last = train(0)` and the check of the refit's files).

Documents that already record the subject:
- `docs/TODO_CONSOLIDATED.md:634`, row B235 (M1 item 26). Its text says: "**open, to be decided by the owner before autonomous replacement on real draws: exact-model check against last training on all draws (12-10, 10:50 AM; 12-25, 1:44 and 1:54 PM)**". It also gives the consequence: a live model that has seen all draws is kept until 300 newer draws are there. Line 41 is the landing line of item 26.
- The saved s847a diff, which holds the second training. Its comparison is not taken, because it compared the new model with itself.

Labels:
- The pair (a judged reference beside an operational refit): **ALREADY RECORDED** as the open owner decision in row B235. The owner's words of 2026-12-27 2:16 and 2:22 PM, quoted in the brief, answer it. I did not read their ruling file (`logs/` is in the main tree, which this job may not touch). Row B235 needs a line naming that ruling at landing.
- The second training on all draws: **ALREADY RECORDED** in the s847a diff, and taken from it.
- The setting `retrain_swap.refit_on_all_draws` and the folder `judged_reference/`: **NEW**.

Not searched: the host, the ser8 archives, the private repository, project files outside the repository, `logs/e2e_session/` (git-ignored, in the main tree).

## What TFM can do with this that it cannot do now, and what turns it on

Today item 26 judges a retrain on 300 held-back draws and puts **the judged model** live. A model trained on all draws can never be compared: it has seen the held-back draws, so the next check refuses it.

With `retrain_swap.refit_on_all_draws: true`, a retrain that passes is followed by a second training on all draws. Two models then stand in the live folder, each with its own record:
- **The operational model**, the refit, in `models/reinforcement/`. Step 6 predicts with it, and Chapter 13 and Chapter 14 measure it.
- **The judged model**, which never saw the held-back draws, in `judged_reference/`, laid out like the live folder. Its pair file names both records.

The next check votes with the judged model, not the refit, even though the live refit has seen every draw. So retraining on real draws can keep going with a model that knows the newest draws. Until now this needed the owner's open decision of row B235.

**What turns it on:** `"refit_on_all_draws": true` in `retrain_swap` of `watcher_policies.json`, besides the switches item 26 already needs (`retrain_histories.mode`, `trigger_approver.retrain`). **Real-draw activation stays held** (owner 2026-12-27). In practice workspaces the setting does nothing (point 9).

**How the first pair comes to be:**
- A live model that has not seen the held-back draws is its own reference, as today. The first accepted retrain then leaves the first pair (test `test_refit_first_pair`).
- A live model that has seen them and has no judged partner whose pair fits is refused as today, with the same words, "...so it has seen N of them ... Nothing was trained; the live model stays" (test `test_refit_pair_that_does_not_fit_asks_the_live_model`).
- How real draws get their first such model is part of the activation, and is held.

**Not to be solved, said here:** a retrain with the setting on costs **two trainings** (Steps 3 and 5 twice). Step 5's `verify_step6_bundle` also runs twice: on the judged files, unchanged, and on the refit's.

## The points, one by one

1. **The setting, off. Done.**
   - `watcher_policies.json:70-71`: `"refit_on_all_draws": false` with a `_refit_note`.
   - `agents/retrain_swap.py:318-319`: `settings_error` refuses anything that is not true or false. A missing key counts as off, so older policy snapshots stay valid.
   - Off means the same journal rows, CHECK keys, file list, words and files as on 9691f25. `test_refit_off_is_as_today` checks the CHECK keys against the 9691f25 set, the journal events `CLONE, CHECK, COPIES, PROMOTING, PROMOTED, REMOVED, STEP6`, no `judged_reference/`, one training, and the words "live model 75". The whole of `test_retrain_histories.py` passes unchanged (284 cases).
   - Tests: `tests/test_retrain_swap.py::test_refit_setting_is_known` (5 cases) and `test_refit_setting_must_be_true_or_false` (the dispatch refuses before any training).
   - One thing differs with the setting off: the bytes of `watcher_policies.json` itself. So `policy_sha256` in WATCHER's decisions differs from 9691f25. That follows from point 1.
   - `test_refit_off_is_as_today` was red before only through the missing key. Its other asserts describe 9691f25.

2. **Judged files in their own folder, then the second training. Done.**
   - `agents/retrain_check.py:735-751`: behind a passed check, and after the existing `verify_step6_bundle` on the judged files (line 734, unchanged), the judged model, Step 2 binding, scored rows and record move by `os.replace` to `<clone>/judged_reference/<same relative name>`. Each is checked against the sum taken before the vote.
   - Then the second training, taken from s847a: `build_from_frozen(..., leave_out_last=0)` and `steps([3, 5], ...)` with `verify(0)`, the same steps, recipe and `_bundle` check, then `verify_step6_bundle` on the refit's files (line 751).
   - `_names` and `_live_seen` are asked of that folder unchanged (`_reference`, lines 524-536).
   - Test: `test_refit_first_pair` (steps `3 clone, 5 clone, 3 clone, 5 clone, 6 live`; the refit's record ends at draw 1511, the judged one at 1210).

3. **One list, one PROMOTING row, a pair file. Done.**
   - Lines 752-761 and 775-776. The list is the judged model, binding, scored rows, record, then `judged_reference/pair.json`, then the operational model, binding, scored rows and record last.
   - `pair.json` holds both sets of file sums (with both record sums) and the judged model's facts.
   - The same `COPIES`, `PROMOTING`, `_copy_beside`, `_promote`, `_put_back`, `_finish` and `recover`. There is no second journal.
   - Test: `test_refit_first_pair` checks the order of the list and the pair file.

4. **The next check asks the judged model. Done.**
   - `_reference` (lines 524-536) takes the judged folder only when both hold: `pair.json` names exactly the live record that stands there, and every judged file has the sum the pair names. Otherwise (no pair, a damaged pair, a pair of another record, a missing or changed judged file) the live folder is asked, as today.
   - `_live_seen` is asked of the folder that votes (line 632). The vote uses `_names(ref)` (line 662).
   - "The live model changed while it was read" (lines 664-666) now checks both: the copied reference record against what was read, and the live record against `record_sum`.
   - Tests: `test_refit_next_retrain_is_judged_against_the_judged_reference`. The live refit has seen all draws, yet the check is decided. `reference.made_with_draws == 1210`, and the harness's `--expect-checkpoint-sha256` for the old side is the judged model's sum, not the refit's.
   - `test_refit_pair_that_does_not_fit_asks_the_live_model` covers four faults: another record, damaged, not whole, judged changed. Each is refused "so it has seen ... Nothing was trained" and leaves every live file as it was.

5. **Step 6 uses only the refit; the reports are the refit's. Done.**
   - Step 6 reads `models/reinforcement/`, which holds the refit. `test_refit_first_pair` checks `prediction.txt` against the refit's model sum.
   - The clone's `diagnostics_outputs` is emptied before the second training (line 742), so `_finish` copies the refit's reports to the live folder for Chapter 14. The judged training's reports stay with the request in `watcher_trigger_approvals/training-<id>/`, as today.
   - The seal and Chapter 13 are not changed. In the test, `prediction_generator._w2_input_identity` reads the refit's record: label end 1511, and it refuses a target at 1510 with "may have seen the target". So the seal guards the refit as it is.

6. **Words and records. Done.**
   - The judged model's record is the `CHECK` row (its files, `made_with_draws`, `votes_sha256`, verdict, totals). `pair.json["judged"]` repeats these beside it.
   - The refit has `refit_of` = the judged record's sum, `made_with_draws`, its files, and the words `"refit of <sum>, not judged on held-back draws"`. These are in `pair.json["refit"]`, in the PROMOTING and PROMOTED rows (`row["refit"]`) and in the printed line "promoted (...); the live model is the refit of <sum>, not judged on held-back draws" (line 295).
   - With the setting on, the `CHECK` row has the key `reference` instead of `live_model`, and `compared` says "the new model against the judged reference". In the first pair it says "against the reference (the live model, which has not seen them)", or "against the floor" when there is no live model.
   - The reason reads "judged reference 91, at most 10 fewer allowed" (line 704). It never says "against the live model" or "better".
   - `keep_result` copies `check` and `promoted` into WATCHER's decision record unchanged, so these words are there (tests read `launch["check"]` and `launch["promoted"]`).
   - Notices: `RETRAIN_REFUSED` carries the CheckRefused text `"{verdict}: {why}; the live model stays"`, so it has the same "judged reference" words. That follows from the code path; no test reads the notice text.
   - "The live model stays" is kept: it is true, the live pair stays.
   - The console: `observation_console/ingest/import_practice.py:932` reads `check.new_model` and `check.live_model`, only from practice runs. The setting does nothing in practice, so the console never sees an "on" record. If it did, the column "draws the live model was made with" would be empty, which is not false. **The console is not changed.**

7. **Failure leaves the old pair whole and in use. Done.**
   - `test_refit_failure_leaves_the_old_pair` covers a refused check, a failed second training ("the second training, on all draws, failed (...); the live model stays"), a full disk, a stop during the second training (`HALTED_BETWEEN_STEPS`) and his No during it (`PERSON_REJECTED_DRAW`). After each, every live file and the old pair are byte for byte as before, and the old pair still fits.
   - `test_refit_kill_at_every_place` sends SIGKILL in a child at 12 places: during the new vote, after the second Step 3, after the second Step 5, after each of the 9 renames, and after `PROMOTED`, before Step 6.
   - Before PROMOTING, the next looks leave everything as before, with the old pair in use.
   - From the first rename on, the operational record stays the old one until the 9th rename. `_reference` never returns half a pair: it returns no pair, the old pair, or the new pair whose refit record stands live. The next looks finish the list, then Step 6 runs with the refit.
   - The first pair case is also covered (kills before PROMOTING keep the old live model).

8. **`git status` stays clean. Done.**
   - `.gitignore` already covers every file of the new folder: `models/` (line 184) matches `judged_reference/models/...`, and `*.json` (line 41) matches the pair file, scored rows and binding.
   - Shown in `logs/point8_git_status.log`: a fresh `git init` folder holding only NEW's `.gitignore` and a full `judged_reference/` lists only `.gitignore` itself.
   - The hidden `.<name>.promote` and `.before` copies stand beside the files only while going live, as they do today in the live folder.

9. **Practice as it is. Done.**
   - `refit = ... and not is_practice_workspace(root, evidence)` (line 630). In a practice workspace the judged model itself plays, also with the setting on.
   - Test: `test_refit_on_in_practice_is_as_today`. The setting is used in synthetic tests only.

## New stops and refusals, and who meets them

| Words | Where | Who meets it |
|---|---|---|
| `refit_on_all_draws is <value>; it must be true or false` | `retrain_swap.py:318` through `watcher_dispatch.py:630` | WATCHER's check before any training. The owner gets the refusal notice, as for a wrong limit. |
| `the second training, on all draws, failed (<step failure>); the live model stays` | `retrain_check.py:749` | `RETRAIN_REFUSED` notice to the owner. The old pair stays. |
| `<name>: the judged copy differs` | `retrain_check.py:741` | A ValueError after the first child. The dispatch turns it into `...; the live model stays` (RETRAIN_REFUSED). |
| `the live model changed while it was read` (now also when the live record changes while the judged model is read) | `retrain_check.py:666` | As today: a refusal before any training. |

## Limits, plainly

- A retrain costs two trainings, and two `verify_step6_bundle` runs. The judged one is kept, unchanged, even though Step 6 never loads the judged model.
- `_live_seen` asked of `judged_reference/`: if the recipes differ, the choice between its two refusal sentences looks at `aligned_workspace(judged_reference)`. It may therefore print "one of the two ... sequence_alignment" where "the recipe has changed" would fit. It refuses either way. Alignment is on only in practice, where the setting does nothing.
- If the setting is turned off after a pair exists, the files in `judged_reference/` stay in the live folder. The next retrain that goes live changes the live record, so the pair no longer fits and nothing reads those files. A judged model file under another family's name stays beside the new one, as it does today in `models/reinforcement/`.
- While a promotion with an older pair is half done, `_reference` finds no fitting pair. A check at that moment would ask the live model and refuse. No retrain starts while one is going live (`going_live`), so this is not met.
- In the first pair, the record says "reference (the live model, which has not seen them)". That is true: in that case the reference is the live model, and it was never judged.
- Chapter 13's sealed outcomes and Chapter 14 measure the operational refit. A check that passes against the judged reference says nothing about the refit's own hit rate. The words never say otherwise.
- Nothing here measures hit rate.
- No attack agent has read this package. By the owner rule, every build gets one before Beta; the lead arranges it.

## Tests

The files changed, full paths in my worktree:
- `/home/michael/.local/state/api-agents/worktrees/20261227-151815-s924a/tests/test_retrain_histories.py`. 27 new cases, all named `test_refit_*`, appended at the end.
- `/home/michael/.local/state/api-agents/worktrees/20261227-151815-s924a/tests/test_retrain_swap.py`. 5 new cases, `test_refit_setting_is_known`.

There are no new test files, so no Gate 22 red is expected from this package.

**Red before, green after:**
- In the base tree with only the new tests (`redtest`): 27 of 27 refit cases fail (`logs/red_before_histories.log`), and 5 of 5 setting cases fail (`logs/red_before_swap.log`).
- In NEW: all pass.

**Five planted faults, each caught** (`logs/planted_summary.txt`, `logs/planted_F*.log`):

| Fault | Caught by |
|---|---|
| F1: the refit votes in the comparison | `test_refit_next_retrain_is_judged_against_the_judged_reference` |
| F2: the pair is taken without checking the judged files | `...does_not_fit...[not whole]`, `[judged changed]` |
| F3: the pair file after the operational record in the list | `test_refit_first_pair`, `test_refit_kill_at_every_place[copy8]` |
| F4: `_live_seen` asked of the live folder, not of the voting model | 19 cases |
| F5: "live model" words with the setting on | `test_refit_first_pair`, `...judged_reference` |

**Runs in NEW**, one file at a time, short form `PYTHONPATH=.:tests`, each started with `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY CUDA_VISIBLE_DEVICES=`. The largest peak was 0.59 GB, so none came near 3 GB. No process was killed for memory.

| File | NEW | Reds compared with BASE |
|---|---|---|
| `test_retrain_swap` | 68 passed, 1 failed | `test_step6_loads_cpu_fixture[None]` wants a card ("Found no NVIDIA driver"). Same text in BASE. |
| `test_retrain_histories` | 284 passed | none |
| `test_practice_loop_item54` | 12 passed, 62 failed | "source ... is not a git checkout". The same 62 in BASE. A git checkout here would need a commit, which this session may not make. |
| `test_watcher_loop_lane_a` (script form; pytest collects nothing) | 39 passed, 1 failed | g21 `git show 2eb65de:...` needs git history. Same text in BASE (`--only G21`). |
| `test_watcher_safety_repairs` (script form) | all PASS except 4 UNAVAILABLE | They need git history. Every line is the same in BASE. |
| `test_sequence_alignment_s909a` | 123 passed, 1 failed | `test_setting_off_ten_target_draws_as_72128a7` needs `git show`. Same text in BASE. |
| `test_console_o2_practice` | 17 passed, 12 skipped | Skipped because node is not here. |
| `test_practice_loop_aligned_s911a` (names `retrain_check`) | 6 failed, 9 errors | `git ls-files` needs a checkout. The same list in BASE. |
| `test_sequence_alignment_lines_s913a` (names `retrain_check`) | 18 passed | none |

Before any run I grepped each file above for absolute paths into `/home/michael/distributed_prng_analysis` and for real dataset, pointer, ledger and seal paths. Every hit stays inside a made-up temp folder (`tmp_path`, `self.tmp`, a stand-in `ssh` in a temp home) or is a quoted source string in a mutation gate. So every file ran.

**One process went to the background without my asking.** The planted-fault loop passed the tool's 120 s limit and the tool moved it to the background. I started no other test while it ran, waited for it, and it ended with exit 0. Every later command ran in the foreground with a longer limit.

**Not run:**
- The forbidden list.
- The git-dependent cases above.
- The card case.
- The node cases.
- Real Steps 3, 5 and 6, the real clone program (`make_loop_workspace.py`), a neural net vote on a GPU.
- `scripts/todo_landing_check.py` and Gate 22.
- No practice run of the owner's was touched.

## Line count by file (program lines: comments and blank lines not counted)

- `agents/retrain_check.py`: +63, −13 (replaced)
- `agents/retrain_swap.py`: +2
- `watcher_policies.json`: +3, −1
- Tests, not counted: `tests/test_retrain_histories.py` +230, `tests/test_retrain_swap.py` +11

## Folders to remove (yours to do; the safety check refused my variable-path `rm -rf`)

The check prints nothing if no process uses them; run the deletes only after it prints nothing:
```
lsof +D /tmp/s924a_trees.Fyzn8M 2>/dev/null
```
```
chmod -R u+w /tmp/s924a_trees.Fyzn8M && rm -rf /tmp/s924a_trees.Fyzn8M
rm -f /tmp/s924a_tree_path
```

## Each point at the end

1 done · 2 done · 3 done · 4 done · 5 done · 6 done (console not changed; it would not say anything false) · 7 done · 8 done · 9 done. Tests done; five planted faults done. The temp trees are not removed (see above).

Files in this folder: `package_s924a.diff` (passes `git apply --check` in a fresh `git archive` tree of 9691f25), `READY_s924a.md`, `logs/`, `SHA256SUMS`.
