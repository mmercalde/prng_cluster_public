BREAK 0 · GAP 1 · NIT 2 — the delta (two status texts and their tests) can go on. The GAP and one NIT are in texts outside the delta; they are named here and not built, as Q5 says.

# ATTACK_s993a — regime rerun R5, two status texts (X-M1-REGIME-RERUN, Beta R4 Q2)

Base: `80fb74af` (`git rev-parse --short=7 HEAD` = `80fb74a`, checked first).
Inputs: `sha256sum -c --quiet SHA256SUMS_lead` in `~/s993a_inputs`: passed (rc 0, no output).
Proof and scratch folders: `/tmp/s993a_tree.7Op2` (removed at the end of the job); nothing else.
Reader: s993a. I did not write any of this code.

## Prior record

Searches run (worktree at `80fb74a` plus the package, from its root):
- `grep -rn "is put back\|not_due\|every other file of the rerun\|get(\"cooldown\")\|['cooldown']"` over `*.py *.md *.json *.html *.js *.sh`, `docs/exchange/` and my own folder left out: the old words appear only in the package's own tests and in the delta.
- `grep -rn 'startswith("not_due\|"not_due\|recorded_by_recovery\|already_recorded' --include=*.py --include=*.html --include=*.js`, outside `docs/`: no program reads the cooldown value.
- `grep -rn "cooldown"` in `agents/*.py chapter_13_orchestrator.py scripts/practice/run_practice_loop.py`: no reader of `approval.json["cooldown"]`.
- `grep -n "REGIME-RERUN" docs/exchange/DEFERRED.md docs/exchange/LEDGER.md`; `ls docs/exchange/{from,to}_beta | grep REGIME`; `grep -n regime docs/TODO_CONSOLIDATED.md`; `grep regime docs/BACKLOG.md docs/LEADS.md`.
- `grep -n "nothing was written\|readable again" docs/exchange/from_beta/X-M1-REGIME-RERUN_R*_BETA_REVIEW.md` and the R4 review in `~/s993a_inputs/in/`: no hit.

Records found:
- Beta R4 review, Q2 (`~/s993a_inputs/in/X-M1-REGIME-RERUN_R4_BETA_REVIEW.md`, and `docs/exchange/from_beta/X-M1-REGIME-RERUN_R4_BETA_REVIEW.md`): the two texts this delta answers.
- `docs/exchange/LEDGER.md:226` (R4 received), `docs/exchange/DEFERRED.md:91` (R4 Q1 deferred).
- `docs/TODO_CONSOLIDATED.md:656` (row B236, item 27) and `:894` (the full rerun, practice only, owner 2026-12-27).

Labels:
- The two texts of the delta: ALREADY RECORDED (Beta R4 Q2; owner 2026-12-29 11:29 AM in the brief).
- Beta R4 Q1, Q4 and Finding 1 (checkpoint byte identity): ALREADY RECORDED. The owner sent them to the backlog; I did not read or test them.
- G1 below ("nothing was written" in the no-COPIES refusal): NEW. No hit in the R1 to R4 reviews.
- N1 (the shared advice lines of the refusal) and N2: NEW.
- Nothing here CHANGES A RULING.

Not searched: the host, ser8 archives, the private repository, project files outside the repository, `logs/e2e_session/` (owner rulings), any dataset, pointer, draw or ledger file.

## Answers

### Q1. Is each text true at every moment it is written or can be read?

**The approval text `not_due (rerun interrupted before seal)`** (`agents/watcher_loop.py:2468`) is written only when the approval was `RUNNING`, its pid is dead, the request is a rerun and `seal_class` is `UNSEALED`. It says two things: no cooldown was recorded, and the rerun stopped before its seal.
- `record_cooldown` for an approval runs only after `run_steps` returns ok (`:4415-4417`), and `run_steps` includes Step 6 (the seal). An unsealed approval therefore never recorded a cooldown, and `not_due` is true.
- "Interrupted before seal" holds at every moment it can be read:
  - a kill before the first rename;
  - a kill after two renames (the delta's tests and `test_undone_rerun_records_no_retrain` in both forms);
  - a kill behind the new checkpoint (`late=True`);
  - a read error on the swap journal (`test_a_read_error_before_the_put_back...`; the only thing said is the bare errno text, which is true);
  - after a finished put-back and the old model's later seal, because it is history and makes no claim about restoration;
  - after a later stop (`decision_lost`, refusals).
- Compared with the old words, nothing in it says the files are back.
- Unchanged: a kill during the seal (PARTIAL_SEAL) or after it does not take this branch. It still goes through `_cooldown_disposition`.

**The refusal state `restoration is incomplete; the checkpoint has not yet been checked`** (`:3793`) is raised only when at least one file named in a COPIES line is not at its recorded old sum after `_put_back`.
- "Incomplete" is true by that condition.
- "The checkpoint has not yet been checked" is true at every point where it is raised. The checkpoint comparison at `:3794` comes after it, and every start re-enters at the same point. No earlier start can have passed the checkpoint step without also writing `PUT_BACK`, and then this branch is not taken again.
- The text claims nothing about what the checkpoint holds, so it is also true after two renames, when the checkpoint is still the old one.
- Shown by run and by planted fault C below.

### Q2. Does anything read the old words, or decide by the start of the cooldown text?
No.
- No program, page or script reads `approval.json["cooldown"]` (searches above).
- The only readers are tests: `tests/test_watcher_loop_lane_a.py:971` (`recorded_by_recovery`, a different branch that is unchanged), `tests/test_practice_loop_item54.py:2661` and `tests/test_s965a_regime_leftovers.py:163`, both updated.
- Nothing tests a `startswith("not_due")`.

### Q3. The whole refusal as a person sees it
Captured from the three cases of `test_put_back_is_written_only_when_every_file_is_the_old_one` (texts below, shortened):

> REFUSED CYCLE_RECORD_UNREADABLE: cyc_…: …/models/reinforcement/best_model.cbm: OSError: not the old file again: models/reinforcement/best_model.cbm, its old sha256 is bcd8…
> The loop needs this file to go on with this draw. After this error no step was run and restoration is incomplete; the checkpoint has not yet been checked.
> First: if decision.json and pre_seal.json were there before, … Do not delete either file.
> Then: Put …/best_model.cbm back exactly as it was, or make it readable again, and run scripts/practice/run_practice_loop.py run again … Until then every start is refused.
> If the file cannot be put right: Start a new practice workspace …

- The second sentence, the delta's text, is true. It no longer contradicts the per-file line or the files on disk.
- The template around it is shared by every unreadable-record refusal, and three parts of it fit this case badly (N1, NIT):
  - the code `CYCLE_RECORD_UNREADABLE`, when the file can be read;
  - "or make it readable again", which does not cure a wrong sum;
  - for a file that did not exist before ("there was none before, remove it"), "The loop needs this file" and "Put … back exactly as it was".

  The per-file line is exact and says "remove it", so following the template advice leads to another refusal, not to harm. Nothing is lost: the old bytes stay beside the file as `.<name>.before`, because `_put_back` skips the file. The refusal does not say where the old bytes are (N2, NIT).
- With two wrong files, the `Then:` line names only the first; the OSError line names all of them (part of N1).
- This template is outside the delta and the owner's scope. Not built.

### Q4. Do the two new tests fail on the old texts and hold Beta's states? Faults planted in the tree copy only, one at a time, restored after each (logs `plantA_*`, `plantB_*`, `plantC_*`):

| Fault | Tests run | Result |
|---|---|---|
| A: old approval text `not_due (the rerun is put back)` | s965a `-k "read_error_before_the_put_back or put_back_is_written"`; item54 `-k undone_rerun` | 4 of 4 failed; 2 of 2 failed |
| B: old refusal text `every other file of the rerun is the old one again` | s965a `-k put_back_is_written` | 3 of 3 failed |
| C: checkpoint put back BEFORE the wrong-file check (the new text would then be untrue) | s965a `-k put_back_is_written` | the `late=True` case failed, the two others passed, as expected |

Beta's states, as the tests hold them:
- **Read error before the put-back:** start returns 2, the injected error was used, the files are still not the old ones, the approval says `INTERRUPTED`, there is no `PUT_BACK`, then two clean starts and all three draws once, with every sum at the old model's seal equal to `before`.
- **Late kill:** the kill falls after `checkpoint_from_step5`, `1 + late` files differ at the refusal (so the checkpoint is still the rerun's), and there is no `PUT_BACK` and no second seal.
- Not held by an assert at that moment: "journal ends in COPIES" and "no new seal" at the read-error point. They are held later by `at_seal == before` and the single pass of `once(3)`. Too small to file.

### Q5. Every other text that `_regime_close` and the approval's resume write

| # | Text | Where | Moment | What is known then | True? |
|---|---|---|---|---|---|
| 1 | `cooldown: not_due (rerun interrupted before seal)` | `:2468` | RUNNING approval, dead pid, unsealed rerun | no seal; no cooldown recorded | yes (Q1) |
| 2 | `cooldown:` from `_cooldown_disposition` (`already_recorded` / `not_due (no Step 5 ended rc 0)` / `recorded_by_recovery`) | `:2468`, `:2539-2549` | RUNNING approval, dead pid, not an undone rerun | unchanged by this package | yes, unchanged |
| 3 | refusal `it has no COPIES line, but … lie beside the live files; nothing was put back` + template state **`nothing was written`** | `:3784-3786` | rerun undo, journal without COPIES, foreign-free `.before` files | in the kill route, **approval.json was rewritten in this same start** (RUNNING → INTERRUPTED, cooldown) | **no: "nothing was written" is untrue (G1)** |
| 4 | refusal `not the old file again: …` + `restoration is incomplete; the checkpoint has not yet been checked` | `:3790-3793` | after `_put_back`, a file not at its old sum | some files may be back, at least one is not, checkpoint not looked at | yes (the delta) |
| 5 | bare `OSError: the old bytes of X are not there` | `retrain_check.py:175`, via `_put_back` | a rerun file live but its `.before` copy missing or changed | earlier files of the list may already be renamed back | true, but says nothing of the state (not counted) |
| 6 | journal `PUT_BACK` | `:3797` | every COPIES file at its old sum, checkpoint rewritten if its sum differed | the files are back; the checkpoint is rewritten but not re-hashed | true for the files; the checkpoint's byte identity is Beta R4 Finding 1, ALREADY RECORDED (backlog) |
| 7 | journal `REMOVED` | `retrain_check.py:93` | after the `.promote`/`.before` copies and the clone are deleted | as stated | yes |
| 8 | `[LOOP] … the rerun ended before its seal (…); the old model seals [6] at the next start` | `:2487-2488` | after `_regime_close(undo=True)` returned, which means `PUT_BACK` | the files are back, unsealed | yes |
| 9 | `[LOOP] … decision.json is lost and was not made again as it was; the old files are back, nothing was sealed, the records are left as they are` | `:2451-2452` | from `:2485`, after a successful undo | the files are back (PUT_BACK), no seal | yes |
| 10 | `[practice] REFUSED [Errno 5] …: …/swap-regime-….jsonl` | journal read error | before any put-back | approval says interrupted (text 1) | yes; captured in `run4_eio_dump.log` |

## Findings

**G1 (GAP). `nothing was written` in the no-COPIES refusal is untrue after a kill.** `agents/watcher_loop.py:3784-3786`, with `_record_refused` default `state="nothing was written"` at `:2385` and `:2405`.
- **Inputs:** the existing test `tests/test_practice_loop_item54.py::test_r2_3b_journal_lost_after_the_renames_is_refused`. A kill after two renames, then the swap journal is lost.
- **What happens:** in the same start, `_reconcile_approval` rewrites `approval.json` from `RUNNING` to `INTERRUPTED`, adding `cooldown`, `interrupted_from` and `interrupted_seen_utc` (`:2469-2471`). After that, `_regime_close` refuses with "After this error no step was run and nothing was written."
- **How shown:** a run. `run5_nocopies_dump.log` holds the refusal text and approval.json before (`"state": "RUNNING"`) and after (`"state": "INTERRUPTED", "cooldown": "not_due (rerun interrupted before seal)"`).
- **Weight:** it is the same kind of claim that got ahead of the state as Beta's Q2, on a rarer path: a journal lost after the renames. Behaviour is right. Every file stays as it was and the next start goes on correctly once the journal is back, as the test shows. Only the sentence is untrue. A person who trusts it could think approval.json is unchanged.
- **Smallest correction (not built; outside the owner's scope of 11:29 AM):** pass a state at `:3786`, for example `"approval.json records the rerun as interrupted; no file was put back"`. That is one argument, and the test's assert for it is one line. The owner decides whether this goes in R5 or the backlog.

**N1 (NIT). The shared template around the delta's refusal does not fit a wrong-sum file.** `:2401-2410`.
- It gives the code `CYCLE_RECORD_UNREADABLE` and the line "make it readable again". For a file that did not exist before, it also says "The loop needs this file" and "Put … back exactly as it was".
- The `Then:` line names only the first wrong file.
- **Shown by:** a run (the three captured texts, Q3). Following the advice leads to another refusal, never to a loss.
- Not built: the template is shared and outside the scope.

**N2 (NIT). The refusal does not say where the old bytes are** (`.<name>.before` beside the live file, left there by `_put_back`, `retrain_check.py:168-169`). Shown by reading. Not built.

No `proposed_s993a.diff`: there is no BREAK, and Q5 says name, do not build. G1's correction is the one-argument change written above.

## What I ran, and what I found right
Each command ran in the foreground, one test process at a time, from `/tmp/s993a_tree.7Op2`, a `git archive HEAD` tree with the package applied and its own git folder (`gitenv16.sh`). Each command had `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY CUDA_VISIBLE_DEVICES=`, PATH with `~/venvs/torch/bin` first, and `PYTHONPATH=<tree>:<tree>/tests`.

Before any run, I grepped both test files for real paths. Every hit (`daily3_current.json`, `sealed_pools.jsonl`, the ledger) is under `tmp_path`, so both files were allowed to run.

| Log | Command | Result |
|---|---|---|
| `run1_s965a.log` | `tests/test_s965a_regime_leftovers.py` whole | **14 passed**, 310 s, peak RSS 561 MB. My first try failed at collection, because I had left `tests/` off PYTHONPATH; that was my command, not the package. |
| `run2_item54.log` | `tests/test_practice_loop_item54.py -k 'undone_rerun or kill_in_a_rerun'` | **6 passed**, 112 s, peak RSS 561 MB |
| `run3_dump.log` | s965a `-k put_back_is_written`, with one added line in the tree copy that writes the captured text to /tmp | 3 passed (Q3 texts) |
| `run4_eio_dump.log` | s965a `-k read_error_before_the_put_back`, with capsys added in the tree copy | 1 passed (Q5 row 10) |
| `run5_nocopies_dump.log` | item54 `-k test_r2_3b_journal_lost`, with dump lines added in the tree copy | 1 passed (G1) |
| `plantA_*`, `plantB_*`, `plantC_*` | Q4 | as in the table |

Each test copy I edited and each planted fault was restored in the tree after use and checked byte-equal (`cmp`) to the package. The package in the worktree was never changed.

Found right:
- both texts, at every moment in Q1;
- no reader of the old words;
- the new tests fail on both old texts, and the late kill really holds a differing checkpoint (fault C);
- the cooldown, journal and checkpoint behaviour is unchanged by the delta: two string literals and tests only (`delta_since_r4.diff`).

## Not tried
- `test_hash_fields_b7_b9_b10_b11`: not run here, as ordered (it killed a job on 12-28). **Left to the lead.**
- The whole test list: the lead runs it. I ran only the two named files and selections.
- Real mode (`real_of(ws) is not None`): its `_record_refused` text differs ("could not be read", "do not delete it"). It is not reachable for a regime rerun, because `rerun` requires `self.practice_request` (`:2460`). This is by reading only.
- Beta R4 Q1, Q4 and Finding 1: by the owner's word, backlog.

## Job notes
- At the start, while making the tree, my command included `git stash create` by mistake. It ran in the worktree, which was clean. `git stash create` makes no stash entry and changes no ref; no other stash command was run.
- No memory kill. The peak was 561 MB.
- Removed at the end, by full typed name: `/tmp/s993a_tree.7Op2`, `/tmp/s993a_wl_good.py` and the `/tmp/s993a_said_*.txt` files.
- The last command, `git config --get core.worktree`, answered nothing (see the closing line of the job).
- `SHA256SUMS` covers every file in this folder except itself.
