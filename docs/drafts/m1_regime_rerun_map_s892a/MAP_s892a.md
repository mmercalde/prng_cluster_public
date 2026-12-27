# s892a: the full rerun after a regime day, and the write-back in the loop: a map by reading

Base: `c7571b6` (checked first). Input sums: all OK. Read on a `git archive HEAD` tree plus the `*.py`, `*.json` and `*.sh` parts of `i08`, `m2`, `i24`, `attr`, `hist`, `i16`, in that order; every hunk fitted. Line numbers are of that tree (`agents/watcher_loop.py` there: sha256 `c7e95d68…`). Short names: **L** `agents/watcher_loop.py`, **A** `agents/watcher_agent.py`, **R** `scripts/practice/run_practice_loop.py`, **C** `agents/retrain_check.py`.

No test file was run. One probe with made-up files in a temporary folder was run (A5). Everything else is by reading. Nothing here measures hit rate.

## Prior record

**Searches** (`grep -n -i`, `grep -rl`): `full rerun|loop_regime_search|regime_shift|sealed.write.back|step1_sealed_grade|new window search` over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`, `docs/TB_RULING_REQUEST_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/*/*`, `docs/drafts/*/*.md`; `survivor_churn` and `child dataset|Step 2 pin contract` over `docs/`; rows B35, B109, B129, B161, B175, B176, B202, B203, B213, B214, B225, B234, B235, B236 of `docs/TODO_CONSOLIDATED.md`; the code by function name.

| Item | Label |
|---|---|
| An approved rerun is refused; the loop then stands still | ALREADY RECORDED: B236; `docs/drafts/m1_item27_landing_set_s858a/READY_i27_land.md:49`, `:74`, `:88` |
| The regime signal can hardly fire without a new Step 1 | ALREADY RECORDED: `docs/CLAUDE_CODE_REPORT_STEP1_PURPOSE_LINEAGE.md` §5.3(c); `docs/CHAPTER_13_AUDIT.md:94`. Not on rows B129 or B236 |
| Opening a search with the reason `regime_shift` and the request's id | ALREADY RECORDED as design: `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md:169` |
| "A running workspace takes no later window search" | ALREADY RECORDED: B234. The three causes in A5 are NEW |
| What a search finds goes live through the gate | ALREADY RECORDED: owner 2026-12-10 09:54, Q1, on B129 |
| Item 26 does not fit a new survivor set, and what is missing (A4) | NEW |
| Write-back not wired; database check; B213; B214 | ALREADY RECORDED: B161, B213, B214 |
| In today's practice workspace the write-back would write nothing (Part B) | NEW |

Nothing here changes a ruling. **Not searched:** the ruling files under `logs/` (git-ignored; quoted from the rows), the host, SER8, the private repository, project files outside the repository.

# PART A: the full rerun

## A1. The road today

| Step | Where |
|---|---|
| Chapter 13 proposes `full_pipeline` when the hit rate fell by more than 0.5 **and** the survivor count changed by more than 0.4 | `chapter_13_triggers.py:505-516`, flag `:527-533` |
| The loop accepts it only in a replay workspace with the switch at `replay`, after a newly counted grade | L:1730-1760 |
| It binds the request to the audit file, the journal and the grade | L:1763-1807 |
| It decides `[1..6]`, approver "person", and prepares `opened_by_ref` for the search | L:3362-3369, L:1648-1650 |
| It writes `pending.json`, prints the commands and ends with 0 | L:3415-3436, L:3986 |
| A person approves. **The road ends at L:4125-4129**; `run_steps` holds a second refusal at **L:3441-3442** | |

**What the refusal waited for** (`watcher_policies.json:216`):

- **Child dataset (B175): landed** in `c7571b6`. It acts only with `step1_manifest_pin`, which the loop's own `run_step` does not set. If set, it would refuse a practice stream: both checks want the version in the program folder (A:1648, `window_optimizer.py:2063`), and practice keeps it in `data/practice/<stream>/`. The loop does not need it: it freezes the cycle's version itself (L:2003-2028) and Step 1 is given that path (A:3272-3285).
- **Step 2 pin (B35, now B202): landed.** WATCHER refuses Step 2 without its pin (A:3685-3697). The other hash items of B35 are open; none blocks a practice rerun.

So neither reason stands in the way in practice any more.

**The road also hardly begins.** The survivor count is that of `survivors_with_scores.json` (`chapter_13_diagnostics.py:1099`). It stays the same until a Step 1 has run. In a practice at `person` that file is not even in the workspace (R:177-178), so the change is 0. The only regime day in the tests comes from setting both thresholds to -1 (`tests/test_loop_entry_replay.py:636`). See question 1.

## A2. What already starts Steps 1 to 6

| Route | As it is? | What would be lost or in the way |
|---|---|---|
| `watcher_requests/` with `pipeline_rerun` | No | The approver allows `[3,5,6]` only and answers `ACTION_NOT_ALLOWED` (`agents/watcher_trigger_approval.py:28`, `:695-699`). Nothing writes such a request |
| Chapter 13's own `--approve`, which calls `run_pipeline(1, 6)` | No | `chapter_13_triggers.py:934`. The loop's requests are audit-only and never reach it |
| Loop-back's next search | No | It replaces a **failed** search and records `watcher_loopback` (A:1477-1560). A regime day has no failed search |
| `run_pipeline` | No in practice; Steps 1 to 5 for real draws | It drops the cycle's frozen version and takes the newest from the program folder (A:5312-5317). It passes no loop hook, so the cycle's child journal stays empty. Its Step 6 is not the loop's seal. It does bring up to three further searches |
| `run_step`, one step at a time, as an approved `[3,5,6]` does | **Yes** | Keeps the cycle's record, pinned histories, version and seal (L:3438-3526). `readback` handles any step list (L:3827-3864). Missing: an open search, since Step 1 stops cleanly without one (A:3426-3440) |

The search ledger already knows the reason `regime_shift` (`utils/step1_search_ledger.py:69`). No code opens one.

## A3. The draws while a search runs for hours

**Practice: no draw is lost, none is graded meanwhile.** The next draw is brought in only after the seal (R:617-621), so the stream waits.

**Real draws: no, not if the search runs inside the loop. This is a finding.** The loop is one process that works through one cycle and holds the workspace claim (L:770-795). A search inside it stops grading and sealing. A draw whose time passes ends `COMPLETE_UNSEALED` (L:3990-3996). Waiting for a person has the same effect: the run ends, and each new start is refused with `WAITING_APPROVAL` (L:2095-2101).

**Smallest way:** the cycle records the request and seals `[6]` with the present model on the same day. The search runs beside it as WATCHER's own `run_pipeline`, in its own process and the live folder. The loop seals from its workspace's own checkpoint, which that run does not touch.

## A4. By which check does the new window go live?

None fits as it is. Item 26 is the nearest.

| Part of item 26 | Fits? |
|---|---|
| The vote: each model on the same draws with its own scored rows (C:525-565) | Yes |
| The limits: 75 hits at 300 numbers, at most 10 fewer at 100 | Yes, unchanged |
| "Same recipe" (C:485, C:517): the recipe includes the survivors file and the Step 2 pin | No. It needs the live model's recipe and the new one apart |
| Files that go live: model, binding, scored rows, record (C:507) | No. Also needed: survivors file, `optimal_window_config.json`, Step 2 config and pin. Without them every later retrain is refused as another recipe |
| 300 held-back draws | Only if the search did not read them. Item 26 itself says this is not known (C:444-450). Otherwise the comparison favours the new window |

## A5. What a practice workspace lacks

Tried with main's own functions on made-up files:

| Search in the workspace folder itself | Result |
|---|---|
| The imported survivors file is an ordinary file | Step 1's finalizer refuses: `PublicationError` (`utils/run_finalizer.py:1406`) |
| The finalizer leaves links | The practice runner refuses the folder at its next start: "aliased path"; also hard links (R:36-70) |
| Full step list in the runner's own check | `STEPS_NOT_ALLOWED_V1`, because R:423 does not pass `allow_full` |

Also missing: the folder `optuna_studies/` (B40), an open search, and `prng_analysis.db`.

- **Stand-in search:** enough for the whole road, the copy back, the failure and the seal.
- **Real search on this one card:** the workspace names `localhost` only, and the worker count is cut to the cards there (`execution_set.py:176`). Main's default is 1,073,741,824 seeds and 3 trials; the workspace's Step 1 manifest must name a smaller range. Time on one card: not measured. Step 2 on this machine alone has not been shown by a run I found.

## A6. The smallest build

**Way 1, my choice: search in a copy beside the workspace, then bring the result back.** Item 26 already does this for Steps 3 and 5. The workspace stays untouched until Step 5 has succeeded, the links stay in the copy, and item 26's comparison can be added later in the same place.

| File | Change | Lines (estimate) |
|---|---|---|
| L `run_steps` (3441), `approve` (4125) | In practice, call the new function; elsewhere the refusal stays | 8 |
| L new `_run_regime` | Make the copy with C's `_make_clone`; copy the workspace's step manifests and its database if there is one; make `optuna_studies/`; open one search (`regime_shift`, the prepared `opened_by_ref`, one chunk of the manifest's size, replacing an earlier one); Steps 1 to 5 by `run_step` with the cycle's hook inside C's `_working_in`; copy the results back, record last; checkpoint in the cycle's folder; Step 6 as today | 65 |
| L `_reconcile_approval` (2374, 2398) | A rerun that failed or was cut before the seal seals `[6]` with the old model, by the road a rejection takes (L:2387) | 8 |
| R:423 | Pass `allow_full` when the cycle carries the regime policy | 1 |
| `watcher_policies.json:216` | The sentence that says dispatch is held | 1 |

**3 files, about 83 lines.** No new switch, queue, lock or gate.

**Tests**, in `tests/test_practice_loop_item54.py` with stand-in steps: `test_approved_rerun_seals_with_the_new_window`, `test_failed_rerun_seals_with_the_old_model`, `test_kill_in_a_rerun_and_the_same_command`, `test_stop_between_steps_of_a_rerun`, `test_second_rerun_replaces_the_first_search`, `test_run_goes_on_after_a_rerun`. Case E09 of `test_loop_entry_replay` and cases G48 and F01 of `test_watcher_loop_lane_a.py` should stay as they are, since they are not practice workspaces. `test_b140_loop_staged_name.py` keeps a list of raises and may need a line.

**Stays as it is:** the request, its binding, the person's yes, rejection, stale requests, `[3,5,6]`, real mode, WATCHER's approver.

**Limits:** one search per approval, no automatic next one; a kill during the copying back needs its own test or the workspace ends; no comparison with the old model before the seal; the copy holds the programs the workspace has committed.

**Way 2: `run_pipeline(1, 5)` in the same copy.** It adds up to three further searches after a failing window. It needs `step1_manifest_pin` off in the workspace and a way to hand it the hook, and an escalation there can set a stop file that ends the practice. Take it if the first practice reruns often end without survivors.

**What real draws need on top:**

1. The request beside the cycle, and the search beside the loop (A3).
2. The policy in real mode; today it answers for replay only (L:1731).
3. Item 26 extended as in A4, and a search that did not read the held-back draws.
4. A way for the loop's real workspace to take over the new model; today only practice has one (L:3632).
5. The owner's open choice on B235: the exact model that was judged, or a last training on all draws.

# PART B: the write-back from inside the loop (M1 item 22)

**Today.** `grade_argv` (L:1483-1496) never passes `--sealed-write-back`. With it, Chapter 13 adds one row per contributing Step 1 trial to `step1_sealed_grade` in `prng_analysis.db` **of the working folder** (`chapter_13_orchestrator.py:91`, `:392-435`, `:528-529`). The loop starts Chapter 13 in the workspace (L:3111).

**What has to be true:**

| Condition | State |
|---|---|
| The database belongs to the same workspace as the grades (Beta R2 finding 1) | In practice true by the working folder, but not checked. For real draws the trials would be in the live folder's database and the grader looks in the workspace's: nothing is written |
| A database with the trials exists | **Not in today's practice workspace:** imported survivors bring none. Each grade would log "no prng_analysis.db in the working folder" (`:409-410`) |
| The sealed record names its Step 1 generation | **Not there today:** setup does not copy `optimal_window_config.json`, so the record says "none" (`prediction_generator.py:1795-1798`) |
| B213: a grade whose cycle fails before the write-back is named in the log | Open. The save at `:512` comes before the write-back at `:529` |
| B214: contributor fields are checked whole | Open (`:139-149`). Needs a record that today's Step 6 does not write |

The second and third become true once Way 1 brings the database and window config back. **So Part A comes first; without it the switch would only add log lines.**

**Smallest build: 2 files, about 22 lines.**

| File | Change | Lines (estimate) |
|---|---|---|
| L `grade_argv`, `c13_interface` | Pass `--sealed-write-back on` when the cycle carries `practice_request` and Chapter 13 knows the option. The regime binding rebuilds the same command (L:1786), so it still matches | 4 |
| L `grade` | Refuse when `prng_analysis.db` in the workspace is a link or lies outside it | 5 |
| `chapter_13_orchestrator.py` | B213: one warning with the record's sha256 when the save fails after a counted grade | 6 |
| `chapter_13_orchestrator.py` `_b161_field_problem` | B214: required keys, null apart from missing, integers in range | 7 |

Tests: `tests/test_b161_sealed_write_back.py` for B213 and B214; `tests/test_practice_loop_item54.py` for the command, a foreign database, and rows written after a rerun. A grade cut off between the grade line and the write-back stays without credit (limit L9 of B161).

**Who reads the grades: nobody.** In the code outside tests and documents, `step1_sealed_grade` appears only in its own writer (`database_system.py:566-671`). The one function that offers earlier Step 1 settings to a new search ranks by `trial_score` alone (`:673-688`; owner 2026-12-19, option (a)). **For the next search nothing changes.** The write-back collects evidence; learning from it needs a reader and the owner's word on the ranking.

# Questions for the owner

1. **What counts as a regime day?** Today's signal needs a changed survivor count, which mostly comes from a new search. *Recommendation:* set the two thresholds in the first practice workspace so the road is exercised. For the real signal, use your rule of 2026-12-10 (Q3): after N retrains in a row without a hit, a new window search. Today that point only writes a notice (`agents/watcher_trigger_approval.py:529-532`).
2. **May the first practice reruns seal without a comparison with the old model?** *Recommendation:* yes, in practice only, each with a person's yes.
3. **For real draws, is item 26's comparison, extended as in A4, the gate you meant on 2026-12-10, 09:54?** *Recommendation:* yes, with a search that did not read the last 300 draws.
4. **Does the new window stand alone, or is it merged with the old survivors?** Step 1 in the live folder merges; a copy starts empty. *Recommendation:* alone in practice, so the result belongs to the new window.
5. **Must B213 and B214 be closed before the write-back goes on in practice?** Both rows leave it to you. *Recommendation:* yes, in the same build, about 13 lines.
6. **Who shall read the sealed grades?** *Recommendation:* decide when the first practice rerun has produced rows. Until then the ranking stays.

REGIME RERUN: road ends at agents/watcher_loop.py:4125-4129 (approve) and :3441-3442 (run_steps); smallest build 3 files, about 83 lines; draws go on while a search runs no (practice: the stream waits and none is lost; real: no if the search runs inside the loop); WRITE-BACK: about 22 lines, read by nothing; questions for the owner 6
