**BREAK 0 · GAP 4 · NIT 4. The package can go on.** Two corrections of a few lines and three missing tests are proposed beside it (`proposed_s925a.diff`). None of the gaps lets a model that has seen a held-back draw vote, and none loses a draw or a model.

# s925a: the one attack on s924a's package (item 26, the judged model beside a refit on all draws)

Base: `9691f25` (my first command printed `9691f25`). Main at launch: `9691f25`.
Inputs: `~/s925a_inputs`. `sha256sum -c --quiet SHA256SUMS_lead` printed nothing, exit 0.
Package: `~/s925a_inputs/in/package_s924a.diff` laid on a `git archive` tree of `9691f25`. It applied without a fault.
Proof and scratch folder: `/tmp/s925a_trees.Rh3s8w` (trees `base`, `new`, `fix`, `chk`, their private git folders `gd_base` and `gd_new`, `scratch/`, `tools/`). I remove it at the end; see "Folders".
Memory: the largest peak of any test command was 0.65 GB. No process was killed for memory.

## Prior record

Searches run in my worktree on `9691f25`. Commands and output are in `logs/prior_record_searches.log`:
- `grep -nEi "judged_reference|refit_on_all_draws|judged reference"` over `docs/PROJECT_FILE_CATALOG.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md` and `docs/LEADS.md`. No hit.
- `grep -nEi "exact-model check|last training on all draws|B235" docs/TODO_CONSOLIDATED.md`. Hits at lines 41 and 634 (row B235).
- `grep -lEi "refit|judged reference|train\(0\)"` over `docs/TB_RULING_*`, `docs/TB_RULING_REQUEST_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*` and `docs/*_AUDIT.md`. The one hit, `docs/CHAPTER_6_ANTI_OVERFIT_TRAINING.md`, is about Step 5's own refit, not this subject.
- `grep -rlEi "refit_on_all_draws|judged_reference|judged reference|s924a" docs/exchange/`. No hit.
- `grep -rlEi "s924a|s925a|refit_on_all_draws" docs/drafts/`. No hit.
- `grep` for "stale best_model", "leftover model" and "_adopt_live_model" in the to-do list, the backlog and the leads. No hit.

Documents that record the subject:
- `docs/TODO_CONSOLIDATED.md:634`, row B235: the open owner decision on the exact-model check and its consequence: "a new search that ends in a model trained on all draws would block every retrain after it for as long". This is the saved s847a diff that READY names.

Labels for what this report raises:
- G1, the words "Step 6 refuses the live folder" when only the judged files are half replaced: **NEW**.
- G2, the second training starts with the first training's model files of the other families: **NEW**.
- G3, three lines of the package that no test guards: **NEW**.
- G4, `_adopt_live_model`, which reads the file list as "model first": **NEW**.
- N1, the setting turned off after a pair blocks every retrain: **ALREADY RECORDED** in kind, row B235. It is the same consequence. READY's sentence that says otherwise is NEW.
- N2 to N4: **NEW** (words and small things).
- Nothing here **CHANGES A RULING**.

Not searched: the host, the ser8 archives, the private repository, project files outside the repository, `logs/e2e_session/` (git-ignored, in the main tree, which this job may not touch).

## Blocked, and not retried

One read was refused by the safety check. It was a `grep` over `tests/test_watcher_safety_repairs.py` whose pattern held the words of a pipeline launch command. I stopped that step and did not retry it another way. That file's earlier path grep (absolute paths, real data, pointer, ledger and seal paths) had already run. Its only hits were made-up names in temporary folders, so the file ran.

## How I ran the tests that need a git checkout

I did not use `gitenv15.sh`'s exported `GIT_DIR`, `GIT_INDEX_FILE` and `GIT_OBJECT_DIRECTORY`. Every child process inherits them, so a test that makes its own small repository and commits in it would have committed into the real worktree's git folder.

Instead, each test tree got a `.git` file that names a private git folder of its own (`/tmp/s925a_trees.Rh3s8w/gd_new`, `gd_base`). Each folder has `HEAD` = `9691f25ce190…` and its own index and object folder, and an `objects/info/alternates` line that reads the main object store. Then `git read-tree HEAD` and `git add -A .`. No commit, no clone, no `git config` command, and no variable exported.

One consequence: a practice workspace (`make_loop_workspace.py create`, which `git clone`s the tree) holds the committed `9691f25` files, not the package's. The practice tests nevertheless test the package's `retrain_check`: they run the learner in the test process (`tests/test_practice_loop_item54.py:142-155`), which imports the tree's own `agents/`.

## Answers, question by question

### 1. Off is today. Yes, shown on a whole practice loop.

- **What I ran:** `test_practice_loop_item54.py::test_every_answer_once_through_the_loop`. It is a whole practice loop through four retrains: not comparable, passed, broken and worse. I ran it three times: in BASE; in NEW with the setting off; and in NEW with `refit_on_all_draws` forced on in the policy that item 26 reads (`attack_tests/test_attack_s925a_practice_on.py`, which wraps `retrain_check.run`). Item 26 ran four times with the setting on.
- **What I compared** (`attack_tests/cmp_ws2.py`, `logs/q1_practice_loop_compare.log`):
  - The same 1,097 paths in all three workspaces.
  - The same four swap journals: the same event order, the same keys in every row, the same verdicts, the same `reason` words and the same file lists.
  - The same record shapes, except two: `watcher_policies.json` (its new key) and `watcher_trigger_approvals/state.json`, where only hash-named and time-named keys differ (decision ids, `charged_cycles`), five of each.
  - The same exit code: the test asserts it, and it passed in all three.
- The longer `test_three_retrains_in_the_loop` passed in NEW (6.3 min). In BASE it passed the nine-minute limit under a load of 8.5 and was stopped by `timeout` (`logs/base_i54_three.log`). It is one test and cannot be split, so the shorter loop above is the comparison.

### 2. Can a model that has seen a held-back draw vote on either side? No road found.

- **The old side** votes from `_reference` (`agents/retrain_check.py:524-536` in NEW). It takes `judged_reference/` only when two things hold: `pair.json` names exactly the live record's sum, and every judged file has its named sum. `_live_seen` is then asked of that same folder (`:632`), and the copied bytes are what votes (`:661-667`).
- **The new side** is trained in a fresh clone on the shortened histories. The refit is made after the vote and never votes.

Roads tried, each by a run (`attack_tests/test_attack_s925a.py`, `logs/new_attack_r1.log`, `logs/new_attack_r2.log`):

| Road | Result |
|---|---|
| `judged_reference/` put back from a backup of the first pair after a second pair went live (a5) | The pair names the first refit, which is not live. No fit; the live refit is asked and refused. |
| The setting turned off after a pair (a3) | The live refit is asked: "No comparison … has seen 251 of them. Nothing was trained; the live model stays." No training was spent. |
| Steps 3 and 5 by hand in the live folder after a pair, a model made with the first 1,150 draws (a4) | The pair no longer fits. The hand-made model, which has not seen them, is the reference (`made_with_draws` 1150). Its checkpoint is the one that voted. The words: "against the reference (the live model, which has not seen them)". |
| The judged record is a link to a copy with the same bytes (a6) | It fits, the vote uses the bytes, and the next promotion replaces the link, not the file it points to. |
| A first pair whose live model was itself a refit, and a pair of another record, damaged, not whole or edited | Covered by s924a's `test_refit_pair_that_does_not_fit_asks_the_live_model`. I read it and it ran green. |

- **Turned off, then on again:** the off retrain that later goes live (once 300 newer draws are there) changes the live record, so the old pair no longer fits. Shown by reading `_reference`. The live-record comparison is the only key.
- **The only road to a wrong reference** is to edit `pair.json` and the judged files so that they agree. That is the same as editing the live model today, so it is not a finding.

### 3. The second training in the same clone: what the real programs find there

These are read in the real programs' text, with one real-program run on made-up counts (no training).

- **Step 3** (`run_step3_full_scoring.sh`) finds nothing to reuse or skip:
  - It removes its history record and Step 2 binding at the start (`:134-136`, `:146-149`).
  - `generate_step3_scoring_jobs.py:246-262` rewrites `scoring_chunks/chunk_NNNN.json` from the same survivors.
  - With `--step2-apply on`, the histories go to a folder named by their sha256 (`:478-540`), and the workers check them by hash.
  - The results folder must be new for each start (`:207-221`, `:894`).
  - WATCHER runs with `force_steps = RETRAIN_STEPS` (`agents/watcher_dispatch.py:541`), so its freshness skip does not apply.
  - Child keys are unique per start (`agents/watcher_loop.py:1059`).
- **Step 5's study** is not reopened. The study name carries the data-context fingerprint, which is built from the draw counts (`meta_prediction_optimizer_anti_overfit.py:1446-1458`, `:2855-2862`). A reopened study is used only with the same fit identity, that is, the same train+val rows (`:3056-3085`, `:3139-3189`). Run on made-up counts, the real function gives fingerprint `7f332078` for the judged training and `a3f96c56` for the refit, so the two studies differ (`logs/q3_step5_study_names.log`).
- **The real split.** `utils/dataset_histories.split_history:58-63` puts Step 1's split on all draws, and the leave-out only shortens the holdout. So both trainings have the same training window. The refit sees the 300 newer draws as holdout labels only. That is by design and is not a finding; it is said so that "trained on all draws" is read right.
- **`diagnostics_outputs`** is emptied before the second training (`:742`). `compare_models/` keeps the first run's folder, and the second run makes its own (`S88_<time>`). The Step 2 pin and `optimal_window_config.json` are the copies checked before the first training, and they are unchanged.
- **`models/reinforcement` holds files of the first training.** See finding G2.
- **The sequence alignment marker:** `aligned_workspace` looks at the clone's source folder (`watcher_loop.py:681-697`). It applies only in practice, where the setting does nothing.

### 4. One pair or the other, never half

Each case was run with the second pair, so an old pair stands (`test_attack_s925a.py` a1, a2, a8, a9, together with s924a's kill test at 12 places):

| Where it breaks | Step 6 uses | The next reference | The record says |
|---|---|---|---|
| A rename fails (EIO) at any of the 9 places and the put-back works (a1, 9 cases) | The old refit | The old pair | `RETRAIN_REFUSED: … the live model stays`. True. |
| The rename fails at place 1 and the put-back fails | The old refit | The old pair | Refused, true. |
| The rename fails at places 2 to 6 and the put-back fails (a1) | The old refit, whole (asserted with `assert_whole`) | Neither pair fits until the next look finishes | **"Step 6 refuses the live folder". Untrue: G1.** |
| The rename fails at places 7 to 9 and the put-back fails | Refused (mixed record) | None until it is finished | True |
| A kill, then a second kill during the recovery: (3,2), (5,1), (7,1), (2,6) (a2) | After the next look, the new refit | The new pair | PROMOTED, STEP6, and `promoted.refit` matches PROMOTING |
| An EIO and then a kill at the first put-back rename, at places 3 and 7 (a8) | The next looks go forward to the new refit | The new pair | `CLONE, CHECK, COPIES, PROMOTING, PROMOTED, REMOVED, STEP6` |
| A `pair.json` of somebody else appears after the check, before going live, in the first pair (a9) | The old live model | None (that file is not a pair) | Refused, with the foreign file kept. **The words say Step 6 may refuse the folder: N2.** |

At no point did `_reference` return half a pair (asserted after every kill). With the setting off and in practice, the list and the journals are those of `9691f25` (question 1).

### 5. The words

- **True:**
  - `CHECK.compared` and `reason`: "judged reference 91, at most 10 fewer allowed".
  - `pair.json` holds `judged` and `refit`; the refit is "refit of <sum>, not judged on held-back draws".
  - The printed `promoted (...)` line.
  - `RETRAIN_REFUSED` notices.
  - There is no success notice at all (`agents/watcher_trigger_approval.py:994`, `:1107-1109` are the only notices), so nothing says "the live model passed".
  - The console reads `check.live_model` only from practice runs (`observation_console/ingest/import_practice.py:932-939`), where the setting does nothing.
  - Chapter 13 reads the live record, which is the refit's.
  - Chapter 14 reads the live `diagnostics_outputs`, which hold the refit's reports.
  - Nothing calls the refit judged.
- **Untrue or misleading:** G1, N2 and N3 below. N1 is a sentence of READY.

### 6. Step 6's parameters, the seal, later cycles, other readers

- **Step 6** gets `{"lottery_history": <frozen file>}` (`watcher_dispatch.py:475`), the same as today. It reads `models/reinforcement` and the root scored rows, which are the refit's.
- **The seal:** `_w2_input_identity` binds the refit's record and its end draw 1511. s924a's test shows it refuses target 1510 ("may have seen the target"). I read the test and it ran green.
- **`training_checkpoint`:** only loop workspaces have one (`watcher_loop.load_checkpoint:1444-1474`). In the loop, item 26 runs only for a practice request (`watcher_loop.py:3490`), where the setting does nothing. The loop takes a promotion over through `_adopt_live_model`, which reads the PROMOTED file list. See finding G4.
- **Other readers or cleaners of the live folder:** no program removes or reads `judged_reference/`. I searched every `rmtree` and `unlink` near the model folder: `chapter_13_diagnostics.py`, `training_health_check.py`, `walk_forward_gate_apply.py` (loop only) and the practice runner.
- **`git status`:** the judged files are ignored (`.gitignore:41` `*.json`, `:184` `models/`). The hidden `.pair.json.promote` and `.before` copies, and the same copies of the scored rows and the binding, are not ignored. The same is true today of the root `.survivors_with_scores.json.promote`. They stand there only while going live, or after a kill until the next look. See N4.

### 7. Three planted faults of my own, in lines s924a did not plant

| Fault | The package's 27 refit tests | My proposed test |
|---|---|---|
| P1 `retrain_check.py:742`: the judged training's reports are not removed before the second training | **All pass** (`logs/plant_P1.log`) | Caught: `test_refit_live_reports_are_not_the_judged_trainings` (`logs/catch_P1.log`) |
| P2 `:752`: the refit row says `made_with_draws` = the judged model's 1,210 | **All pass** (`logs/plant_P2.log`) | Caught: `test_refit_row_says_all_draws` (`logs/catch_P2.log`) |
| P3 `:664-665`: the second look at the live record while the judged reference is read is removed | **All pass** (`logs/plant_P3.log`) | Caught: `test_refit_live_record_changed_while_the_judged_reference_is_read` (`logs/catch_P3.log`) |

On the package unchanged, all three new tests pass (`logs/catch_pristine.log`). After each plant, the file was put back, and its sum was checked against the package's (`15991b40…`).

## Findings

### G1 (GAP): the words "Step 6 refuses the live folder" when only judged files are half replaced
- **Where:** `agents/retrain_check.py:262-265` (the text is unchanged by the package, but the package puts five judged files in front of the operational ones).
- **Inputs:** a second pair going live; a rename fails at places 2 to 6 (the judged files and `pair.json`), and the put-back fails too (for example the disk).
- **What happens:** `RETRAIN_PROMOTION_UNFINISHED: … 1 of 9 live files are new and the old ones could not be put back (…). Step 6 refuses the live folder; WATCHER tries again at its next look`. In fact the operational model, binding, scored rows and record are the old refit's, whole, and Step 6 predicts with them. This goes to the owner as a notice. Off, the text is true as it was.
- **How shown:** run, `test_a1_failed_rename_with_a_pair[False-2..6]`, with `assert_whole` on the live folder (`logs/new_attack_r1.log`).
- **Smallest correction:** in `proposed_s925a.diff` (6 lines). When every non-judged file is still the old one, the text says "The live model is the old one, whole, and Step 6 predicts with it; the judged reference beside it is not whole". Otherwise the old words stay.
- **Tried:** in tree `fix`, `test_retrain_histories.py` passes whole (284), and a1, a2 and a8 pass (`logs/fix_retrain_histories.log`, `logs/fix_attack.log`, `logs/fix_attack_a1.log`). With the setting off, the text is today's.

### G2 (GAP): the second training starts with the first training's model files of the other families
- **Where:** `agents/retrain_check.py:735-742`. Only the winner's files, as named by its record, are moved to `judged_reference/`. Before the first training the package removes the old model's files ("Step 5 starts without the old model's files", `:669-670`). Before the second training it does not.
- **What the real Step 5 leaves:** compare-models copies, it does not move, each successful family's canonical file into its family folder (`meta_prediction_optimizer_anti_overfit.py:1092-1098`). So `models/reinforcement/` keeps up to four `best_model.*` files of the first, shortened training. The second run backs them up as its "baseline" (`:884-889`). They come back as "the bytes found before this child ran" when a child fails (`:1168-1179`). And the neural net's final fit accepts an existing `best_model.pth` when its worker wrote no `neural_net_trial-1.pth` (`:4007-4011`).
- **What happens:**
  - Today no road both succeeds and ends with a stale file named by the refit's record. With `--step2-apply on`, a failed child fails the whole Step 5 (`:1150-1186`), so the second training is refused. The winner's files are copied over the canonical ones (`:1215-1226`).
  - But the refit's training does not start as the first one did. One fault in a worker (a zero exit without a checkpoint written) would give the refit the first training's neural net under a record that says "all draws". No test can show it, because the stand-in Step 5 makes all its files new.
- **How shown:** by reading the lines named.
- **Smallest correction:** in `proposed_s925a.diff` (2 lines). Before the second training, unlink each of `MODEL_FILES` in `clone/<models>`. **Tried:** in tree `fix`, 284 of 284 pass in `test_retrain_histories.py`.

### G3 (GAP): three lines of the package that no test guards
- **Where:** `retrain_check.py:742` (Chapter 14's reports are the refit's), `:752` (the refit's `made_with_draws`), and `:664-665` (the live record is looked at again while the judged reference is read).
- **What happens:** P1, P2 and P3 above each pass all 27 refit tests. P1 regressing would make Chapter 14 read the judged training's family reports as the operational model's, which is an untrue record. P2 regressing gives an untrue `pair.json`. Without P3's look, a change of the live record during the read is caught only after the training, by `:765` ("another model went live while this one was trained"), so a training is spent.
- **How shown:** runs (`logs/plant_P*.log`, `logs/catch_*.log`).
- **Smallest correction:** the three tests in `proposed_s925a.diff`, as `tests/test_retrain_refit_s925a.py`. If the lead prefers, they go at the end of `tests/test_retrain_histories.py` instead. Note: a new test file gives the Gate 22 red that the order expects.

### G4 (GAP): `_adopt_live_model` reads a PROMOTED list as "model first, scored rows second to last"
- **Where:** `agents/watcher_loop.py:3668-3686`, lines 3680 and 3684.
- **Inputs:** a PROMOTED row with the setting on: `[judged model, judged binding, judged scored, judged record, pair.json, model, binding, scored, record]`.
- **What happens:** it copies every file by its basename into one folder, so the judged files and the refit's overwrite each other by name. It takes `files[0]`, the judged model, as the model that the record names. When the refit's family differs from the judged one (another file extension), the loop would seal with the refit's record and the judged model's file.
- **Not reachable today:** the loop hands requests to item 26 only for a practice request (`:3490`), and the setting does nothing in practice (`retrain_check.py:630`). Both ask `is_practice_workspace`, and its answers agree.
- **It matters at activation** if a loop is ever the road for real draws.
- **How shown:** by reading.
- **Smallest correction (not tried, not in the diff):** take the files that do not start with `judged_reference/`, or name the model by its role, not its place. This is said here so that it is not forgotten at activation.

### N1 (NIT): READY's limit text about turning the setting off
READY says: "The next retrain that goes live changes the live record, so the pair no longer fits". With the setting off while a refit is live, every retrain is refused, "the live model was made with the first 1511 draws … so it has seen 251 of them. Nothing was trained", until 300 newer draws are there (run a3). This is row B235's recorded consequence, so it is already recorded. READY should say it: turning the setting off after a pair is not a clean undo.

### N2 (NIT): the words of a foreign file in `judged_reference/`
- **Where:** `retrain_check.py:250-254`.
- **What happens:** for a foreign `judged_reference/pair.json` (run a9) the refusal says "if it does not name these files, Step 6 refuses the folder until Step 5 has run on them". Step 6 never reads `judged_reference/`. The refusal itself is right and keeps the foreign file.

### N3 (NIT): `_live_seen` and the "changed while it was read" text call the judged reference "the live model"
- **Where:** `retrain_check.py:478-503` and `:666`.
- **What happens:** when the judged reference is asked, a refusal reads "the recipe has changed since the live model was made", "the live model's record is missing", or "the live model changed while it was read". The refusal is right, the noun is wrong.
- **How shown:** by reading.

### N4 (NIT): links and transient files in `judged_reference/`
- A `judged_reference/` that is a link to a folder elsewhere is written through: the next promotion changed the outside folder (run a7). The live folder behaves the same way today.
- The `.promote` and `.before` copies of `pair.json`, the scored rows and the binding are not git-ignored (`git check-ignore`; see question 6), as with the root ones today. So `git status` shows `?? judged_reference/` only while going live, or after a kill until the next look.

## What I tried and found right
- Inputs: the sums match. The package applies.
- NEW, one file at a time, short form, every command started with `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY CUDA_VISIBLE_DEVICES=`, with a private git checkout:

| File | NEW |
|---|---|
| `test_practice_loop_item54` (all 74, in 7 parts under nine minutes each, scratch under `/tmp/s925a_trees.Rh3s8w/scratch`) | 74 passed (`logs/new_i54_p0.log`, `p1`, `p2b`, `p2c`, `p3`, `three`). The 62 that s924a could not run all pass. |
| `test_practice_loop_aligned_s911a` (15, in 3 parts) | 15 passed |
| `test_sequence_alignment_s909a` | 124 passed (s924a's one git red now passes) |
| `test_watcher_safety_repairs` (script form) | every line PASS, none UNAVAILABLE, `COMPLETION SENTINEL: PASS` |
| `test_watcher_loop_lane_a` (script form) | 40 passed, 0 failed (g21 now passes) |
| `test_retrain_histories` | 284 passed |

  No red, so no comparison with BASE was needed. BASE was run for question 1 (`logs/cmp_base_every.log`).
- Before each run I grepped the file for `/home/michael`, `distributed_prng_analysis` and real dataset, pointer, ledger and seal paths. Every hit is a made-up name in `tmp_path` or a temporary folder, or a quoted source string, so each file ran.
- Every place of the kill list, the put-back, a second kill and the foreign file (question 4). Never half a pair.
- The study names, the chunks, the results folder and the hash binding of Step 3 and Step 5 on a second start (question 3).
- The seal, Chapter 13, Chapter 14 and the console (questions 5 and 6).

## What I did not try
- A real Step 3, Step 5 or Step 6, a real clone by `make_loop_workspace.py` for the retrain, a vote on a card, a run on rigs. Forbidden here.
- G2's worker fault (a zero exit without a checkpoint) on the real Step 5. It needs a training.
- `test_three_retrains_in_the_loop` in BASE (passed the nine-minute limit; see question 1). `test_retrain_swap` and `test_console_o2_practice` (s924a ran them; they were not on my list).
- The forbidden list. `scripts/todo_landing_check.py` and Gate 22.
- Real-draw activation, which is held.

## Files
- `ATTACK_s925a.md`: this report.
- `proposed_s925a.diff`, on `9691f25` with the package laid on. `git apply --check`, then `git apply`, gives exactly tree `fix`. It holds G1 (6 program lines), G2 (2 program lines) and G3's three tests (`tests/test_retrain_refit_s925a.py`).
- `attack_tests/`:
  - `test_attack_s925a.py`: a1 to a9.
  - `test_attack_s925a.fix_tree_version.py`: a1 with G1's words.
  - `test_attack_s925a_practice_on.py`: question 1, with the setting on.
  - `test_attack_s925a_catch.py`: the three catch tests.
  - `plant.py`, `cmp_ws2.py`, `runpart.sh`.
- `logs/`: every run named above, the searches, the question 1 comparison and the question 3 names.
- `SHA256SUMS`.

## Folders
`/tmp/s925a_trees.Rh3s8w` is removed. `lsof +D /tmp/s925a_trees.Rh3s8w` and `ps` printed nothing; then `chmod -R u+w /tmp/s925a_trees.Rh3s8w && rm -rf /tmp/s925a_trees.Rh3s8w`, and `ls` confirms it is gone. Pytest's temporary folders were inside it (`--basetemp`, `TMPDIR`). Nothing else outside this folder was written. Proof and scratch folders left: none.
