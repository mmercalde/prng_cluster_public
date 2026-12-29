# READY s958a: the third and last correction round on the model pair (M1 item 26, row B235)

Base: c97a1c21 (`git rev-parse HEAD` in the worktree; first command gave `c97a1c2`, as the brief asked). Main: not read (no network, no `git fetch`); the brief names `c97a1c2`.
Proof and scratch folders: test trees `/tmp/s958a_trees/{base,baseoff,new,red,pkg,fresh,fresh_applied,check,deltacheck,final_a,final_b}`, git view `/tmp/s958a_git`, logs `/tmp/s958a_logs` (copied into `logs/` here); all removed at the end of this job, after an in-use check showed no process working in them. pytest's own folders under `/tmp/pytest-of-michael/` are left to pytest's own clean-up.
Inputs: `sha256sum -c --quiet SHA256SUMS_lead` in `~/s958a_inputs`: **rc 0, every sum matches.**

## Prior record

**Searches run** (in the worktree at `c97a1c2`, 2026-12-28; scope `S` = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange`):
`grep -rlE '<term>' $S` for `refit_on_all_draws` (1 file), `judged_reference|judged reference` (3), `loop_workspace.json` (3), `B235` (8), `B238` (2), `Real-draw activation|real-draw activation` (4). I read the hits that bear on this round: rows B235 and B238 (`docs/TODO_CONSOLIDATED.md:634`, `:637`); the R1 request (`docs/exchange/to_beta/X-M1-MODEL-PAIR_R1_ALPHA_REVIEW_REQUEST_judged_model_beside_refit.md:9-10, 27, 43-45`); the R2 request and Beta R2 (inputs). Code read: `agents/watcher_dispatch.py`, `agents/retrain_check.py`, `agents/watcher_loop.py` (`read_json`, `load_workspace`, `real_binding`, `is_practice_workspace`, `_watcher_retrain`, `_adopt_live_model`), `agents/watcher_trigger_approval.py:695-715, 975-1003`, `chapter_13_orchestrator.py:695-725`, `watcher_policies.json`.

**Documents that already decide or record the subject:** Beta R2 (`X-M1-MODEL-PAIR_R2_BETA_REVIEW.md`, Q1 to Q5, finding 2); the R2 request (its limits 1 to 4); row B235 (item 26, off; what turns it on; the owner's open question); row B238 (loop on real draws, off, what turns it on); the owner's orders of 2026-12-27, 2:16 and 2:22 PM, quoted in the R1 request `:9-10`; his yes of 2026-12-28, 7:59 PM, and his rule of 7:56 PM (quoted in the brief).

| Item of this round | Label |
|---|---|
| Q1, an unreadable marker gives a single model on an accepted request with the setting on | ALREADY RECORDED (Beta R2 Q1) |
| Q3, untrue words when the flush behind the last put-back fails | ALREADY RECORDED (Beta R2 Q3) |
| Finding 2, the marker's sum is lost | ALREADY RECORDED (Beta R2 finding 2) |
| Q4 and Q2, words of the request | ALREADY RECORDED (Beta R2 Q4, Q2) |
| Activation table rows from B235, B238 and R1 request limits | ALREADY RECORDED (each cited in the table) |
| The loop on real draws hands no retrain request to WATCHER's approver; on real draws an accepted request comes only from Chapter 13's own route (activation row 4) | NEW, by reading code; I found no row that says it in those words |
| Row B235 still calls "exact-model check against last training on all draws" open, while the owner answered "YES" on 2026-12-27, 2:16 PM | ALREADY RECORDED (R1 request `:9`); the row's wording is out of date, a document change for the finisher, not made here |

Nothing here CHANGES A RULING.

**Not searched:** the hosts, ser8 archives, the private repository, project files outside the repository, `logs/e2e_session/` (git-ignored owner rulings; I used only his words quoted in tracked documents and in the brief).

---

## What TFM can do with this that it cannot do now, and what turns it on

**With this package, and the setting on, WATCHER can keep two models after an approved retrain passes:** the judged model, kept in `judged_reference/` as the reference for the next check, and a refit on all draws that Step 6 predicts with. Both keep their own records. Compared with the package as Beta read it:
- **No silent single model.** When the loop marker is there but cannot be read or is not a valid marker, nothing is trained. The live model stays, and the owner's notice gives the reason.
- **One reading.** That one reading of the marker decides the pair. Its path and sha256 (or "absent") go into the CHECK line.
- **True words.** A put-back whose last flush fails is reported from the sums of every file.

**What turns it on:** `retrain_swap.refit_on_all_draws` set to `true`, together with everything item 26 needs (see the activation table). The setting ships as `false`. **With it off, this place is as on main: the dispatch does not look at the marker.**

Nothing here measures hit rate. Nothing is judged by whether any seed is found.

## Point 1 (Q1): the workspace is told once. DONE

- **Code:**
  - `agents/watcher_dispatch.py:509-526`, the new `_workspace_kind()`, replaces `_replay_or_unknown`. It reads the marker once and gives one of three answers:
    - `("pair", "absent")` when `os.path.lexists` is false;
    - `("single", {path, sha256})` for a marker with `mode` `replay` (every practice workspace is one, `watcher_loop.py:670-678`);
    - `("pair", {path, sha256})` only when the existing `load_workspace` (`watcher_loop.py:325-350`) accepts the folder. The marker it reads must also equal the one read here; otherwise `ValueError`, "the marker changed while it was read".
    - Anything else gives `("unknown", reason)`: a directory, a dangling link, an unreadable file (EIO), malformed JSON, a non-object, `{"mode": "real"}` alone, any `LoopRefusal`.
  - It is asked at `:554`, where `practice` is asked, **only when `refit_on_all_draws` is `true`**.
  - The answer goes to the end: `:572` → `retrain_check.run(..., workspace=...)` (`agents/retrain_check.py:611`). The refit condition is `:637`: setting `true`, answer `pair`, provenance `accepted`.
  - `practice`, the flag for training curves (`watcher_dispatch.py:483`, `:575`), is unchanged and still its own flag.
- **The stop, `watcher_dispatch.py:563-564`:** with the setting on, `unknown` raises the ordinary `Refused` before the first training, with the reason and the words "with refit_on_all_draws on, no training starts".
- **Why not `RepairableRefusal`:** by my reading it does not reliably ask again. Inside `_dispatch_checked_request`, a refusal before the first child becomes `CheckRefused` whenever a live model exists (`:578-582`). `CheckRefused` is recorded as not retryable (`:746-752`), and so the approval is used up. Only without a live model does `RepairableRefusal` reach the retry path (`:770-776`). So I took the ordinary refusal.
- **Who meets the stop:** WATCHER's approver, and through it the owner. The notice is `RETRAIN_REFUSED`:
  - with a live model: "No comparison at 100 numbers was possible: <path> cannot be told for a workspace: <error>; with refit_on_all_draws on, no training starts. Nothing was trained; the live model stays.";
  - without a live model: the same reason, with "Resolve the named problem before submitting a new request."
- **Each refusal of `load_workspace` at this place:**
  - `NOT_A_LOOP_WORKSPACE` (unreadable, or not the workspace schema): right. That is no marker of a workspace.
  - `WORKSPACE_MODE` (not replay, and no real binding: `loop_real_mode` off in the folder's policies, or `configs/real_stream.json` refused): right. The loop itself would not run there either, so the folder is not known to be real. This also covers a real workspace whose switch the owner has turned off: no pair, and a reason is given.
  - `WORKSPACE_PATH_MISMATCH` (the marker names another folder, e.g. a copied workspace): right.
  - `WORKSPACE_STREAM_UNDECLARED` and `WORKSPACE_EXECUTION_SET_UNDECLARED`: right, not a valid marker.
  - **Limit:** `load_workspace` does not compare the marker's pinned binding with the current config. That is `require_real_binding`, `:407-420`, which the loop asks at its start. A real marker whose config sha changed still counts as real here. By the brief, I added no second check of my own.
- **Tests, red on the package and green after:**
  - `tests/test_retrain_histories.py::test_refit_workspace_told_once` (`:2953`; helper `plant_marker` `:2905`): seven marker states, each with the setting on and off.
  - Setting on:
    - `none` and `real` make the pair, and `replay` stays one model;
    - EIO, directory, dangling link and `{"mode":"real"}` alone train nothing, the live model is unchanged, and the owner's notice names the reason.
  - **On the package these were red:**
    - EIO promoted a single model;
    - directory, dangling and `{"mode":"real"}` alone made a pair (Beta's table);
    - `none`, `real` and `replay` had no `loop_marker` key (point 3).
  - Setting off: one model, as on main, and the check keys of `9691f25`. Every marker access made inside `_dispatch_checked_request` goes through main's own `is_practice_workspace` or inside `run`. **On the package all 7 were red, each through `_replay_or_unknown` (`logs/red_off_detail.log`). On `c97a1c2` without the package all 7 pass (`logs/main_off.log`).**
  - Here, "real" and "EIO" use a stand-in for `load_workspace` on the live folder only.
- **Beta's own fixture:** the real one is asked in the new file `/home/michael/.local/state/api-agents/worktrees/20261228-200117-s958a/tests/test_model_pair_workspace_s958a.py`. It uses the bound real-mode fixture `real` of `tests/test_loop_real_mode.py:52-94`. Each run first passes `load_workspace` and `require_real_binding`. Then: one EIO on the marker read, a directory, a dangling link, `{"mode":"real"}` alone, a replay marker, no marker. All 7 were red on the package (no `_workspace_kind`), and all are green.
- **Changed tests:**
  - `test_refit_on_in_practice_is_as_today` (`:2708`) loses two cases: "dispatch says practice" (a stand-in for `_is_practice_request`, which no longer decides the pair) and "the marker cannot be read" (now refused, covered above). It keeps the `loop_trigger` and replay cases, with `loop_marker` among the keys.
  - `test_refit_only_where_the_workspace_is_known` is removed; its function is gone.
  - `tests/test_practice_loop_item54.py:2241`: the stand-in of a request on real draws also passes `workspace=("pair", "absent")`.
- **Planted faults, both caught:**
  - (1a) `path.is_file()` in place of `os.path.lexists`: directory and dangling went red in both files (`logs/plant1a.log`);
  - (1b) the stop on `unknown` removed: EIO, directory, dangling and alone went red (`logs/plant1b.log`).

### From the passed check to PROMOTING (`agents/retrain_check.py:740-790`): no failure ends in another model

| Step | Line | What a failure does now | Test |
|---|---|---|---|
| check refused | 740-741 | `CheckRefused`; nothing goes live | `test_refit_failure_leaves_the_old_pair[refused]` |
| Step 6 check of the judged files | 744 | error → `CheckRefused` "…; the live model stays" (dispatch `:576-577`; `hook.first` is false after a training) | `test_refit_failure_from_the_check_to_promoting[first Step 6 check]` (new) |
| judged files set aside in the clone, sum check | 748-751 | error → refused, live unchanged | `[judged set aside]` (new) |
| first training's model files removed | 752-753 | the same road (OSError) | not planted separately; the same handler as the row above |
| first training's reports set aside | 754-757 | `CheckRefused` | `test_refit_live_reports_are_not_the_judged_trainings` |
| histories on all draws, second Steps 3 and 5 | 759-765 | `CheckRefused` "the second training, on all draws, failed" / a stop | `test_refit_failure_leaves_the_old_pair[second training, stop, his no]`, `test_refit_kill_at_every_place[second 3, second 5]` |
| `_bundle` of the refit | 766 | refused | `[second bundle]` (new) |
| Step 6 check of the refit | 767 | refused | `[second Step 6 check]` (new) |
| `pair.json` written | 773 | refused | `[pair.json]` (new) |
| a newer live model meanwhile | 780-781 | `CheckRefused`; the newer model stays | `[newer live model]` (new) |
| `COPIES` journal line | 782 | refused | `[COPIES]` (new) |
| copies beside the live files | 783 | refused (full disk, sums) | `test_refit_failure_leaves_the_old_pair[full disk]` |
| stop or his No | 784-787 | `return False`, nothing touched | `[stop]`, `[his no]` |

The new test is `test_refit_failure_from_the_check_to_promoting` (`tests/test_retrain_histories.py:3030`). In each case: no "6 live", no clone or leftovers, no `pair.json`, and the live files are as before. It is **green on the package as well** (`logs/steps_pkg.log`). **So no line in this stretch needed a correction, and none was made.**

## Point 2 (Q3): true words when putting back fails. DONE

- **Code:** `agents/retrain_check.py:261-271`. The words now come from the sums of all files of the promotion:
  - all old: "All N files of this promotion are as they were before it; only the flush of the folder failed";
  - all new: as before ("The new model stands whole in the live folder; its Step 6 starts when going live is finished");
  - else: "n of N live files are new, m old" (the existing phrase, which `test_failed_replacing_is_put_back_or_told_as_unfinished` asks for).
  - Nothing is said about Step 6 or the reference unless the sums show it. The one such clause kept is "no operational model is available", only when there was no old record and none is there now.
  - The state stays `Unfinished`, and the next look goes on as today.
- **Removed claims:** "Step 6 refuses the live folder", and "The live model is the old one, whole, and Step 6 predicts with it; the judged reference beside it is not whole". Both were judged from the operational files alone.
- **Test:** `tests/test_retrain_histories.py::test_flush_fails_behind_the_last_file_put_back[single, pair]` (`:2984`), Beta's way:
  - the second `.promote` rename fails with EIO, the first `.before` rename puts back the one changed file, and the flush right behind it fails with EIO;
  - all 4 (single) or 9 (pair) files are as before;
  - the words say so, and contain neither "refuses", "not whole" nor "stands whole";
  - the next look completes.
  - **Red on the package** ("Step 6 refuses…" and "…not whole"), green after.
- **Changed test:** `test_refit_first_deployment_that_fails_claims_no_old_model` (`:2819`) now asks for "no operational model is available" without the old opening.
- **Planted fault, caught:** "old" counted over all files but the first (`logs/plant2.log`).

## Point 3 (finding 2): the marker's sum. DONE

- **Code:** `agents/retrain_check.py:732-733`. The one key `loop_marker` goes into the existing CHECK journal line. Its value is `{"path", "sha256"}` of the bytes of the one successful read in `_workspace_kind`, or `"absent"`.
- **No CHECK line has a reason:** `unknown` stops before any CHECK line. Its reason goes into the existing refusal and notice. No new record.
- **With the setting off there is no key,** so the CHECK keys are those of `9691f25`.
- **Tests:**
  - `test_refit_workspace_told_once[True-none|real|replay]` compare the key with the sha256 of the marker file. They were red on the package (`KeyError`).
  - The unit file compares the sum with the bytes in the bound real workspace.
- **Planted fault, caught:** the sum of other bytes (`logs/plant3.log`).

## Point 4 (Q4, Q2): the words for the request. DONE

**With the setting off, these differ from `c97a1c2`.** Its program files equal `9691f25`'s, and the commits between are documents.
1. **The loop's take-over of a promoted model:** `_adopt_live_model`, `agents/watcher_loop.py:3674-3684`. It drops the judged entries (they never occur with the setting off). It also checks that the model the record names (`step5_identity.checkpoint_sha256`) is the model file. Another digest, or none, stops the take-over with "… is not the model that its record names".
   - **Correction of R2's "before it writes anything", as Beta measured:** the check is made when the loop reaches the record, the last file. The files before it may already be written into the per-swap copy folder when the check fails. The checkpoint is published only after that, behind the scored-row check (`:3687`).
2. **A live sidecar changed right behind its copy into the clone is refused before the training,** not after it: `agents/retrain_check.py:672-674`, "the live model changed while it was read". On `9691f25`, Steps 3 and 5 ran first and the later check refused (Beta R2 Q4). Neither promotes.
3. **Truer words for a first deployment that fails:**
   - put back whole: "no model goes live" (`:272`);
   - not put back: the sums of point 2 (`:261-271`), "no operational model is available" where it applies.
4. **A non-boolean `refit_on_all_draws`** is refused by `retrain_swap.settings_error` (`agents/retrain_swap.py:318-319`). As shipped (`false`) this changes nothing.

**The R2 request's "one more look at the marker file" is no longer a difference:** with the setting off the dispatch does not ask (point 1).

## Point 5: the activation table (what must be true before `retrain_swap.refit_on_all_draws` can be on in main)

| # | Requirement | Shown by | State today | Who | His decision? |
|---|---|---|---|---|---|
| 1 | The owner lifts the hold on real-draw activation | R1 request `:9`, his words of 2026-12-27, 2:16 PM: "Real-draw activation remains held."; `watcher_policies.json:70` note "Off until real-draw activation" | held | owner | **yes** |
| 2 | Item 26 acts at all: `retrain_histories.mode` `on` and `trigger_approver.retrain` `watcher` | `watcher_policies.json:17-20`, `:231-234` ("WATCHER requires the B129 activation prerequisites"); row B235 "**Off:** it acts only with…"; row B233 (configuration order in `READY_la59.md`) | `off`, `person` | owner (switches; the B129 checklist) | yes |
| 3 | The request is `accepted`; `loop_trigger` never refits | `agents/retrain_check.py:637-638`; `agents/watcher_trigger_approval.py:708` (`loop_trigger` approved only in a practice workspace) | code in place | — | no |
| 4 | An accepted request on real draws must reach the approver. The loop hands requests to WATCHER **only in practice** (`agents/watcher_loop.py:3490-3491`, `self.practice_request`), so on real draws it comes from Chapter 13's own route, a RETRAIN proposal written as `accepted` (`chapter_13_orchestrator.py:702-708`), in the folder WATCHER watches | code, as read | Chapter 13's route exists; its LLM check and daemon on real draws are B129 / B8 matters; not run with item 26 | owner for the run; the B129 list | yes (B129) |
| 5 | The folder is known: no loop marker, or a real workspace that `load_workspace` accepts (loop real mode, row B238: `loop_real_mode` `on`, `configs/real_stream.json`, `create --real`) | this package, point 1; row B238 "What turns it on" | done by this package; B238 itself OFF | — / owner for B238 | B238: yes |
| 6 | A live model that has not seen the held-back 300 draws (or none). Otherwise every retrain is refused "has seen" until 300 newer draws are there | row B235 ("today's live model has seen all draws, so WATCHER would keep it until 300 newer ones are there"); R1 request limit 2 (`:44`) | open; how real draws get their first such model is not decided | owner | **yes** |
| 7 | Accept, or decide against, that turning the setting off behind a pair is no clean way back (the live refit has seen the held-back draws) | R1 request limit 3 (`:45`); R2 request limit 4 | stated limit | owner | yes |
| 8 | Real runs never made with this code: the real clone program, real Steps 3, 5 and 6, a neural-net vote on a GPU; and the card test `tests/test_retrain_swap.py::test_step6_loads_cpu_fixture[None]` (red without a card, here and on main) | row B235 "Not run"; row B238 "one timed real Step 6 and the test files that only VM101 can run"; `logs/test_retrain_swap.log`, `logs/swap_base_cpu_fixture.log` | not run | a VM101 run with his yes | yes (the yes for the run) |
| 9 | This package lands: Beta's review of R3, the Claude attack the project rule asks for, his landing | CLAUDE.md "Beta reviews" (before-commit class), "Every build gets an attack agent" | READY here | lead, Beta, owner | the landing is his |
| 10 | Row B235's sentence "open, to be decided … exact-model check against last training on all draws" is brought in line with his "YES" of 2026-12-27, 2:16 PM | `docs/TODO_CONSOLIDATED.md:634`; R1 request `:9` | decided, wording stale | finisher (documents) | no (already decided) |

I found no other requirement in code, rows or tracked rulings. The cost of two trainings per accepted retrain (R1 request `:27`) is a fact, not a requirement.

## Every new stop or refusal, and who meets it
- `watcher_dispatch.py:563-564`, setting on and workspace unknown: WATCHER's approver refuses before any training. The owner gets the `RETRAIN_REFUSED` notice with the reason, and the live model stays.
- `_workspace_kind` "the marker changed while it was read" (`:522-523`): part of the same refusal.

There are no other new stops. Point 2 changes words only.

## Limits
1. The real workspace's pinned binding (config sha, root) is not compared at this place (see point 1). The loop's own start does that.
2. The `unknown` refusal uses up the approval when a live model exists, as every refusal before the first training does there today (`watcher_dispatch.py:578-582`). After repairing the marker, the owner gives a new request. It is not retried by itself.
3. When the marker cannot be told, Beta's other "silent" direction is now a refusal, so a damaged marker in a folder costs that retrain. That is the owner's rule: no other model in place of the pair.
4. In `test_refit_workspace_told_once`, "real" and "EIO" use a stand-in for `load_workspace` on the live folder. The real `load_workspace` on a bound real workspace is asked in `tests/test_model_pair_workspace_s958a.py`. The end-to-end case with a real bound workspace and the retrain fixture together was not built, which keeps the testing proportionate.
5. "only the flush of the folder failed" is inferred: every sum is old and putting back raised. The error itself is quoted in the same notice.
6. A test of this suite writes `watcher_decisions.jsonl` into the root of the tree it runs from. It appeared only in my temporary tree (`/tmp/s958a_trees/new`), never in main or the worktree. That test was not identified; the file was removed with the tree.
7. Gate 22 red from the new untracked test file is expected. Its allowlist is not touched.

## Line count (net program lines; limit 25 more than the package)
| File | vs `c97a1c2` (+/−) | vs the package as Beta read it (+/−) |
|---|---|---|
| `agents/retrain_check.py` | 90 / 20 | 17 / 18 (net −1) |
| `agents/watcher_dispatch.py` | 25 / 0 | 21 / 8 (net +13) |
| `agents/watcher_loop.py` | 7 / 4 | 0 |
| `agents/retrain_swap.py` | 2 / 0 | 0 |
| `watcher_policies.json` | 3 / 1 | 0 |
| **program total** | | **net +12 (limit 25)** |
| tests: `test_retrain_histories.py` 625/0, `test_practice_loop_item54.py` 103/0, `test_retrain_swap.py` 14/0, `test_b140_loop_staged_name.py` 2/1, new `tests/test_model_pair_workspace_s958a.py` 58 | | |

Not changed: the comparison, the thresholds, the recovery by the journal, `L` (only called), Steps 3, 5 and 6, the setting (`false`).

## Tests run (short form, `PYTHONPATH=.:tests`, one file or one part at a time, foreground, `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY CUDA_VISIBLE_DEVICES=`, torch venv first on `PATH`, in `git archive` trees under `/tmp/s958a_trees`)
| File | Result | Peak RSS |
|---|---|---|
| `test_retrain_histories` in 3 parts | 120 + 93 + 106 = **319 passed** | 0.59 GB |
| `test_retrain_swap` | 68 passed, 1 red: `test_step6_loads_cpu_fixture[None]`, "Found no NVIDIA driver". **The same text on `c97a1c2` without the package** (only the tree path and a temporary sha differ; `logs/swap_base_cpu_fixture.log`) | 0.53 GB |
| `test_watcher_trigger_approval` | 248 passed | 0.08 GB |
| `test_loop_real_mode` | 83 passed | 0.51 GB |
| `test_b140_loop_staged_name` | 38 passed, 151 subtests | 0.10 GB |
| `test_practice_loop_item54` in parts (git view as in `gitenv15.sh`) | 29 + (8 + 6 + 7 + 6) + 22 = **78 passed**. Its 3 `test_loop_takes_the_operational_model_of_a_pair` cases were red until their stand-in passed `workspace` (`logs/item54_part02.log`, then `logs/item54_pair.log`) | 0.59 GB |
| `test_b179_no_final_before_target` | 13 passed | 0.08 GB |
| new `test_model_pair_workspace_s958a` | 7 passed | 0.08 GB |
| Red on the package as Beta read it (`5d4743c4…`) with this round's tests | `logs/red_histories.log` (16 red; the 7 cases of the step table pass), `logs/red_unit.log` (7 red) | |

- **The tool moved one run to the background:** item54 parts 2 and 3 in one command ran over 10 minutes. It was waited for, and nothing else ran beside it.
- **Part 2 hit its 540 s limit** (`logs/item54_part01.log`, rc 124). It was rerun in four pieces.

No file passed 3 GB, and no process was killed for memory.

**Path check before running:** I grepped every file above (and `test_stage_release_u3.py`, which the real-mode file imports) for `/home/michael`, `distributed_prng_analysis`, and dataset, pointer, ledger and seal names. Every hit is a made-up name inside the test's own temporary folder, or the tree's own `REPO`. No file was held back.

**No Telegram:** `/usr/local/bin/cluster_notify.sh` does not exist on this machine. Every `notify_telegram` call fails before it sends, and the histories fixture also stands it in (`tests/test_retrain_histories.py:75`).

The git view for item54 used my worktree's own git folder, read-only, with a private index (`/tmp/s958a_git/index`) and object folder; its alternates are main's objects. The worktree's index was not changed (its time stayed 20:01).

## Not run
- The forbidden list of the brief: none of it was run.
- `test_watcher_loop_lane_a`, `test_watcher_safety_repairs`, `test_loop_real_cycle` and every other test file that names a changed path. They belong to the landing proof.
- Any real training, search, Step, card, rig, other machine or network.
- Full proof.

## Files here
- `package_s958a.diff`: the whole package on `c97a1c2`. `git apply --check` passes in a fresh `git archive` tree, and the tree it makes is the tree that was tested.
- `delta_since_r2.diff`: the delta on Beta's package `5d4743c4…`. The package plus the delta gives the same tree.
- `READY_s958a.md`, `logs/`, `SHA256SUMS`.

## Each point
1. Q1: **done**.
2. Q3: **done**.
3. Finding 2: **done**.
4. Q4 and Q2 words: **done** (section "Point 4").
5. Activation table: **done**.
6. Tests: **done**, with the limits above.
7. Delta: **done**.
