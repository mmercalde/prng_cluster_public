**BREAK 0, GAP 1, NIT 3. The package can go on.** The GAP has a tried correction of a few lines (`proposed_s967a.diff`).

# ATTACK_s967a: a short read of the model pair, third round (s958a)

Base: `e305c197` (first command `git rev-parse --short=7 HEAD` gave `e305c19`). Main: not read (no network). The program files of HEAD equal c97a1c2's, the package's base: `git diff --stat c97a1c2 HEAD -- agents tests watcher_policies.json` is empty.
Inputs: `sha256sum -c --quiet SHA256SUMS_lead` in `~/s967a_inputs`: **rc 0, every sum matches.**
Proof and scratch folders: test trees `/tmp/s967a_trees/{pkg,true,fix,plant1,plant2}`, logs `/tmp/s967a_logs`, probes `/tmp/s967a_probe`. All of them are removed at the end of this job (see "Clean-up"). The logs are copied into `logs/` here.
Not run here, left to the lead: `test_hash_fields_b7_b9_b10_b11` (as the brief says), and every other test file of the landing proof.

## Prior record

**Searches run** (in the worktree at `e305c19`, 2026-12-28; scope `S` = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange`). Each search is `grep -rlE '<term>' $S`:
- `refit_on_all_draws`: 1 file (R1 request);
- `judged_reference|judged reference`: 3 (R1 request, R2 request, Beta R2);
- `B235`: 8;
- `X-M1-MODEL-PAIR`: 5 (R1 and R2 requests, Beta R1 and R2, LEDGER);
- `_workspace_kind|loop_marker`: 0;
- `switched off merely by convention`: 0.

I read:
- row B235 (`docs/TODO_CONSOLIDATED.md:649`), the line that holds "Off", "Before it goes on" and "open, to be decided by the owner";
- the owner's words of 2026-12-27, 2:16 and 2:22 PM, quoted in the R1 request (`docs/exchange/to_beta/X-M1-MODEL-PAIR_R1_ALPHA_REVIEW_REQUEST_judged_model_beside_refit.md:9-10`);
- Beta R2, whole (`docs/exchange/from_beta/X-M1-MODEL-PAIR_R2_BETA_REVIEW.md`);
- READY_s958a and the package diff, from the inputs.

| Item raised here | Label |
|---|---|
| A replay-looking marker that `load_workspace` refuses still gives one model on an accepted request with the setting on (GAP 1) | NEW. It is the mirror of Beta R2 Q1's "other direction" (ALREADY RECORDED, Beta R2 Q1), which the package closed only for markers that say real |
| An unreadable marker refuses a `loop_trigger` retrain, which never refits (NIT 1) | NEW |
| The words after a failed put-back leave foreign or missing files unnamed, and count a file whose new and old bytes are the same twice (NIT 2) | NEW; the sentence itself is ALREADY RECORDED (Beta R2 Q3; READY point 2) |
| The policy note gives "Off until real-draw activation" as the owner's, but his words are "Real-draw activation remains held" (NIT 3) | NEW |
| Real-draw activation held; pairs on real draws decided ("YES, retain my previous ruling") | ALREADY RECORDED (R1 request `:9-10`; row B235) |
| First-model eligibility; turning the setting off behind a pair is no clean way back | ALREADY RECORDED (R1 request limits 2 and 3; READY activation rows 6 and 7) |

Nothing here CHANGES A RULING.

**Not searched:** the hosts, the ser8 archives, the private repository, project files outside the repository, and `logs/e2e_session/` (the owner's rulings there are git-ignored; I used only his words quoted in tracked files and in the brief).

---

## Findings

### GAP 1: a marker that only looks like replay gives one model, without a word, where the pair is due
- **Where:** `agents/watcher_dispatch.py:520-521` in the package: `if marker.get("mode") == "replay": return "single", seen`. This runs **before** `load_workspace`, so a replay marker is never checked.
- **Inputs:**
  - `refit_on_all_draws` is `true`, `retrain_histories.mode` is `on`, the approver is `watcher`;
  - an accepted request;
  - in the live folder, a `loop_workspace.json` with `"mode": "replay"` that is not this folder's workspace. Examples: a marker copied over from a practice workspace (it names another folder), `{"mode":"replay"}` alone, or a wrong schema.
- **What happens:** `_workspace_kind` answers `single`, `retrain_check.run` sets `refit` false, and one model is promoted. The CHECK line carries `loop_marker` with its path and sum. But nothing tells the owner that the pair was due and was not made: there is no `compared` key, the words are the ordinary single words, and there is no refusal. Beta R2 Q1 found the same fault in the other direction (`{"mode":"real"}` alone made a pair). The package closed that direction through `load_workspace`, but not this one.
- **How shown:** a run, `logs/probe_kind.log`, which compares each marker with `load_workspace` in a made-up folder:
  - a copied practice marker that names another folder: `_workspace_kind='single'`, while `load_workspace` refuses it (`NOT_A_LOOP_WORKSPACE`);
  - `{"mode":"replay"}` alone: `single`, while `load_workspace` refuses it.

  The tests themselves rely on this: `plant_marker` (`tests/test_retrain_histories.py:2921`) writes `{"schema": "made-up", "mode": "replay"}`, and `test_refit_workspace_told_once[True-replay]` expects one model from it.
- **How likely:** rare. It needs a stray or damaged marker in the real live folder. It matters because it is exactly the owner's "never silently substitute a different model".
- **Smallest correction:** in `proposed_s967a.diff`, first hunk. Ask `load_workspace` for every marker that is there, and only then read `mode`: `single` for replay, `pair` for real.
  - A true practice workspace still passes: the loop runs only where `load_workspace` accepts it.
  - **Tried** in `/tmp/s967a_trees/fix`. The unit file passes, 7 of 7 (`logs/fix_ws.log`); its replay case uses the bound fixture, so it is a real replay workspace.
  - In the histories subset (`logs/fix_hist.log`), 3 cases go red, and each needs only its expectation changed:
    - `test_refit_workspace_told_once[True-replay]` and `test_refit_on_in_practice_is_as_today[accepted, a replay workspace]`: their made-up replay marker is now refused. That is the correction doing its job. The test should either plant a marker that `load_workspace` accepts or expect the refusal.
    - `[loop_trigger, a later look fails]`: this comes from NIT 1's hunk (no `loop_marker` key on a `loop_trigger` request).

### NIT 1: an unreadable marker refuses a practice retrain that could never be a pair
- **Where:** `agents/watcher_dispatch.py:554` and `:563-564`. The marker is asked for every request once the setting is on. `retrain_check.run` never refits a `loop_trigger` request (`agents/retrain_check.py:637-638`).
- **Inputs:** the setting on, a practice workspace (`loop_trigger`), and a marker read that fails (EIO, half-written JSON).
- **What happens:** the request is refused before training, the approval is used up (READY limit 2), and the cycle goes on with the old model. The loop does not stop: `_watcher_retrain` says "Refused or failed: the cycle goes on with the old model" (`agents/watcher_loop.py:3564-3600`). So a single-model retrain, which the setting cannot affect, is refused. This is a needless restriction, not a wrong result. It is rare, because the loop itself reads the same marker at each start.
- **How shown:** by reading.
- **Smallest correction:** ask `_workspace_kind()` only when `request.get("provenance") == "accepted"`. This is the second hunk of `proposed_s967a.diff`, tried with the first. Then the practice path is byte for byte as with the setting off.

### NIT 2: the words after a failed put-back leave some files unnamed
- **Where:** `agents/retrain_check.py:261-271`.
- **What happens** (all from `logs/probe_words.log`; 14 mixtures run through the real `_finish`, with stand-ins for `_copy_beside`, `_promote` and `_put_back` that lay out the state):
  - one foreign file and 3 old: "0 of 4 live files are new, 3 old". The foreign file is not named;
  - the model file missing and 3 old: the same words;
  - one file whose new bytes equal its old bytes: "3 of 4 live files are new, 2 old". The counts add up to more than 4, because that file counts both ways.
- **Judgment:** no sentence is untrue. Every "all old" or "all new" sentence matched the bytes, in every mixture tried (cases 1, 2, 7, 8, 9 and 13).
- **Smallest correction (optional):** add "k other" when `new + was < len(files)`. No diff.

### NIT 3: the policy note credits the owner with "Off"
- **Where:** `watcher_policies.json:70`, the note "Off until real-draw activation (owner 2026-12-27)".
- **What it should say:** his words are "Real-draw activation remains held." (R1 request `:9`). The hold itself is kept by other switches; see Q3.

---

## Q1: one reading of the marker, to the end
- **The setting is read twice, but from one dict.**
  - The approver reads `watcher_policies.json` once per look (`agents/watcher_trigger_approval.py:1126`, `policies = read_object(policy_path)`). It hands that same object to the hook (`:954`).
  - The dispatch (`hook.policies["retrain_swap"]`, `watcher_dispatch.py:554`) and `retrain_check.run` (`limits = hook.policies["retrain_swap"]`, `retrain_check.py:621`) both read that object. Nothing in between assigns into it (grep of `policies[` in dispatch and check).
  - `settings_error` validated it before both (`_needs_check`, `watcher_dispatch.py:643-661`, which is called at `:740` before `:744`).
  - **So changing the policy file between the two readings changes neither of them.** By reading.
- **Retry:** a `RepairableRefusal` is retried at a later look, with a new hook, a new policy read and a new marker read (`_dispatch_checked_request` starts again). The old answer is not carried over.
- **Recovery by the journal after a kill** (`retrain_check.recover`, `:306-369`):
  - A kill after `PROMOTING` is finished from the files listed in that line. Those files are the pair, or the single model, that the one reading decided.
  - A kill before `PROMOTING`, including a kill during the second training, is never trained again. It is told as "cut off … the live model stays".
  - The recovery never asks the marker, and needs not. By reading.
- **Roads tried to one model in place of the pair:**
  - an absent marker gives `pair`. I planted a fault that turns "absent" into no answer: 38 cases red (`logs/plant1.log`);
  - a stop or a failure in the second training returns or refuses with nothing live (READY's table; `test_refit_failure_*` green);
  - **the one open road is GAP 1.**
  - I found no road to a pair where only one model was right. `pair.json` names both sets of sums, `_reference` checks every judged file and the live record (`retrain_check.py:530-542`), and a mismatch falls back to the live folder, as without the setting.

## Q2: the words after a failed put-back
I ran 14 mixtures through the real `_finish` (`logs/probe_words.log`):
- single files: all old, all new, mixed, foreign, missing, identical bytes;
- a first deployment: all absent, all new, the record absent, the model absent;
- a pair over a pair: judged files new and refit files old, or all old;
- a first pair over a single.

Every sentence is true by the bytes. The gaps are in NIT 2. "No operational model is available" appears only where there was no old record and none is there now (cases 8 and 10). It does not appear in case 11, where the record is new and the model file is absent. That sentence claims nothing, and Step 6 would refuse that folder.

**Does the next look go on?** Each case raises `Unfinished`, and the journal stays open. `recover` catches `Unfinished` and gives it a notice and its action (`retrain_check.py:357-360`). The next look calls `_finish` again:
- all old or all new: it finishes;
- with a foreign or a missing file: it closes with REFUSED words, as on main (`:236-253`).

`test_flush_fails_behind_the_last_file_put_back[pair]` and `[single]` show, green, that the next look completes. Beta measured the same.

## Q3: the setting itself (`true` in my scratch copy `/tmp/s967a_trees/true`)
- **(a) On main as shipped (mode `off`, approver `person`), nothing acts differently.**
  - The setting is read only in `_dispatch_checked_request` and `retrain_check.run`, plus `settings_error`, which accepts `true` (grep, all files outside `tests/`).
  - Both readers are reached only through an approval hook, which exists only when WATCHER approves, and only when `_needs_check` passes, which needs `retrain_histories.mode` `on` (`watcher_dispatch.py:659-660`).
  - Nothing outside the tests reads the CHECK line's keys (grep).
  - By reading.
- **(b) In a practice workspace with both switches on, as the practice runs have them, one model is still promoted.**
  - The marker says replay, so the answer is `single`, and a `loop_trigger` request never refits anyway.
  - **Run:** I set `true` in the shipped file and ran four practice tests of `tests/test_practice_loop_item54.py`. They copy the shipped `watcher_policies.json` into the practice folder and switch on `retrain_histories` and the `watcher` approver (`:1580-1582`). The tests were `test_three_retrains_in_the_loop`, `test_refused_retrain_goes_on_with_the_old_model`, `test_loop_takes_the_operational_model_of_a_pair` and `test_replaced_live_record_after_two_retrains_stops_nothing`: **7 passed** (`logs/item54_true.log`, 476 s, 0.57 GB; the tree had its own git folder from `gitenv16.sh`).
  - **What is new there:**
    - the dispatch reads the marker once more (`read_bytes`, then `load_workspace`);
    - the CHECK line gets the key `loop_marker`;
    - an unreadable marker gives a refusal.
  - **Can that refusal stop a practice that runs by itself?** No. A refused retrain leaves the cycle going on with the old model (`watcher_loop.py:3564-3600`), and the loop's own start reads the same marker. It costs that cycle's retrain (NIT 1). With NIT 1's hunk, even that goes.
- **(c) Tests that read the shipped file and change with `true`:**
  - `tests/test_retrain_swap.py::test_refit_setting_is_known`: 5 red. It asserts that the shipped value is `false` (`:425`). The rest of that file was not run with `true`.
  - `tests/test_retrain_histories.py` (its fixture loads the shipped `retrain_swap` block, `:1267-1268`):
    - the subset `-k 'refit or flush or pair'`: 9 red. These are `test_refit_off_is_as_today` (it asserts `false`), the seven `[False-*]` cases of `test_refit_workspace_told_once`, and `test_flush_fails_behind_the_last_file_put_back[False]`. Each means "off" and takes "off" from the shipped file;
    - the rest of the file: 54 red of 255 (`logs/hist_rest_true.log`). Each failure I read is an expectation of one model:
      - a second "3 clone, 5 clone" in the step list (17 + 7 + 5 cases);
      - `judged_reference/*` among the promoted files (8);
      - `live_model` renamed `reference` (3);
      - in `test_failed_replacing_is_put_back_or_told_as_unfinished[at 2-4, not back]`, the judged files now come first, so a failed rename there is put back whole ("RETRAIN_REFUSED … the live model stays", which is true for that layout).
    - I found no failure that showed a wrong result.
  - `test_b140_loop_staged_name`: 38 passed (`logs/b140_true.log`).
  - `test_model_pair_workspace_s958a`: 7 passed (`logs/ws_true.log`).
  - **So landing `true` means the "off" tests must set `false` themselves:** about 14 test functions in two files, plus the two that assert the shipped value. That is the cost.
- **(d) Is there one genuine reason, by a line, to land it `false`? I found none.**
  - Real draws are held by switches that the setting does not touch:
    - `retrain_histories.mode` `off` (`watcher_policies.json:17-20`);
    - `trigger_approver.retrain` `person` (`:231-232`);
    - `loop_real_mode` `off` for the loop on real draws (row B238).
  - The owner's own words decide pairs on real draws ("Retraining on all available history - YES"; "The fully refitted model serves as the operational prediction model", R1 request `:9-10`). His hold is "Real-draw activation remains held". That hold is on activation, not on this setting.
  - **Does landing `true` take any of the table's rows 1, 6 and 7 in advance?**
    - **Row 1** (the hold): no. The hold stays in the three switches above.
    - **Row 6** (a live model that has not seen the held-back draws): no. The "has seen" refusal is the same with `true` and `false` (`_live_seen`; `retrain_check.py:640`).
    - **Row 7** (turning the setting off behind a pair is no clean way back): not taken now. A pair can exist only after he flips the held switches on a non-replay folder. But with `true` shipped, flipping them means pairs from the first accepted retrain. So row 7 should be put to him together with row 1, not after it.
  - **Shipped `false`, the place is switched off by convention only.** The note on `:70` (NIT 3) is the only line that says it should be off.

## Q4: by the owner's own question
- **Temporary limitation:** the `false` itself (Q3 d).
- **Unnecessary restriction:** the refusal of `loop_trigger` requests on an unreadable marker (NIT 1).
- **Duplicate function:** with the setting on, the marker is read three times in one dispatch: in `is_practice_workspace` (through `load_workspace`), and twice in `_workspace_kind` (`read_bytes`, then `load_workspace`). The practice flag, which serves the training curves, stays a separate question, as Beta asked. `_workspace_kind` reuses `load_workspace` rather than copying it. This costs a few small reads, not a fault.
- **Performance:** two trainings per accepted retrain is the owner's design. I found no new cap, wait or gate.

## Planted faults of my own (both caught)
1. In `watcher_dispatch.py:572`, the dispatch passes `None` in place of `("pair", "absent")`, so a request with no marker silently trains one model. **38 red** in `test_retrain_histories -k 'refit or flush or pair'` (`logs/plant1.log`).
2. In `retrain_check.py:270`, "no operational model is available" is said whenever there was no old record, even when the new model stands whole. **2 red**, `test_refit_words_when_the_new_model_stands_whole[True-*]` (`logs/plant2.log`).

## Tests run
Each command is one file, in the foreground, under `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY CUDA_VISIBLE_DEVICES=`, with `timeout 540` and the torch venv first on `PATH`, in `git archive HEAD` trees with the package applied (`logs/run.sh.txt`).

| File | Shipped (`false`) | `true` in the shipped file | Peak RSS |
|---|---|---|---|
| `test_model_pair_workspace_s958a` | 7 passed | 7 passed | 0.09 GB |
| `test_retrain_histories -k 'refit or flush or pair'` | 64 passed | 9 red, 55 passed | 0.58 GB |
| `test_retrain_histories -k 'not (refit or flush or pair)'` | not run (the lead's) | 54 red, 201 passed | 0.58 GB |
| `test_b140_loop_staged_name` | 38 passed, 151 subtests | 38 passed, 151 subtests | 0.10 GB |
| `test_retrain_swap -k 'refit_setting or shipped'` | not run | 5 red, 4 passed | 0.09 GB |
| `test_practice_loop_item54`, 4 tests (7 cases) | not run | 7 passed | 0.57 GB |
| tried correction: unit / histories subset | 7 passed / 3 red (expectations, see GAP 1) | — | 0.58 GB |

- No file passed 3 GB, and nothing was killed for memory. Nothing ran in parallel or in the background.
- **Path check before running:** I grepped each file I ran (and `test_loop_real_mode.py`, `test_stage_release_u3.py`, which the unit file uses) for `/home/`, `distributed_prng_analysis` and `/mnt/`: 0 hits in each. The dataset, pointer, ledger and seal names they use (`daily3*.json`, `sealed_pools.jsonl`, …) are made-up files written inside the test's own temporary folder or fixture root. Every file ran.
- **Git:** only the `true` and `pkg` trees got their own `.git`, through `gitenv16.sh` (alternates to the main clone's objects, read-only). `git -C <tree> rev-parse --git-dir` gave `.git`, and `core.worktree` was empty in both. Nothing was exported.
- **A stray file:** `watcher_decisions.jsonl` appeared in the root of `/tmp/s967a_trees/true` only (READY limit 6), never in the worktree or main. It is removed with the tree.

## Tried and found right
- Q1: the setting, the retry and the journal recovery (above).
- The marker-changed-while-read check: `load_workspace(...).marker != marker` (`watcher_dispatch.py:522`).
- The words in every all-old or all-new mixture, with the next look going on.
- `_reference` falls back to the live folder on any mismatch.
- Practice with `true` gives one model.

## Not tried
- A kill test of my own during the second training; I relied on READY's `test_refit_kill_at_every_place`, which is green in the subset.
- The full `test_retrain_swap`, `test_watcher_trigger_approval`, `test_loop_real_mode`, the rest of `test_practice_loop_item54`, and `test_hash_fields_b7_b9_b10_b11`: all left to the lead.
- Any real training, Step, card, rig, network, or any file of the owner's.
- Nothing here measures hit rate. Nothing is judged by whether any seed is found.

## Clean-up
After an in-use check, I removed `/tmp/s967a_trees`, `/tmp/s967a_logs` and `/tmp/s967a_probe` by their full names. I also removed the 18 small folders my probes made (`/tmp/s967a_kind_*`, 4, and `/tmp/s967a_words_*`, 14), each typed by its full name. The last command, `git config --get core.worktree` in this worktree, answered nothing. Both are recorded in `logs/cleanup.txt`.

## Files here
`ATTACK_s967a.md`, `proposed_s967a.diff` (tried in a copy; the package is not changed), `logs/` (the test logs, both probes and their output, the runner, the clean-up record), `SHA256SUMS`.
