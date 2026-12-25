# READ l135a: item 54, the last small round (Codex cx-lo54)

Reader: l135a. I wrote none of this package. Reading only: I ran no program of this repository,
no test and no Python that imports it.

## Prior record

**Base and inputs.** `git rev-parse --short=7 HEAD` printed `7569cf9`. In `~/l135a_inputs`,
`sha256sum -c --quiet SHA256SUMS_lead` exited 0 with no output. I applied `package_lo54.diff` to
this worktree with `git apply` to read the built files. The hashes of the 15 built files equal
READY's list (all checked with `sha256sum`). I read `delta_since_lm54.diff` whole (474 lines).

**Searches**, run in this worktree at `7569cf9`:

1. `/bin/grep -rnEil 'item 54|ITEM54|practice.loop|grade_without_decision|PRACTICE_GRADE_INTERRUPTED|require_practice_running|TFM_WATCHER_HALT_PATH'`
   over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_*
   docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange`.
   Six files hit.
2. `/bin/grep -rnEi 'loop-histories pinned|named_step_inputs'` over `docs/TODO_CONSOLIDATED.md docs/exchange`.

**What the hits say** (I read the lines around each hit):

- `docs/TODO_CONSOLIDATED.md:15,418`: item 45 landed. Its stop file is behind `TFM_WATCHER_HALT_PATH`,
  unset by default.
- `docs/exchange/to_gemini/X-M1-ITEM45_R1_…persistent_halt.md` and `from_gemini/X-M1-ITEM45_R1_GEMINI_REVIEW.md`:
  item 45's stop file and its review.
- `docs/exchange/to_beta/X-M1-ITEM47_R1_…rig_power_on.md:113,130,189`: item 47 has already recorded
  its clash with item 54 at `watcher_agent.py` (the changed `check_all(step, …)` line, the test lists)
  and the order of the two landings.
- `docs/exchange/to_beta/X-ONE-DATASET_R1_…step3_guard.md:164`: on main, the item 6 loop with
  `--loop-histories pinned` stops at Step 3. NIT 1 below therefore matters little in practice.
- `docs/exchange/to_beta/X-ITEM6-PLAN_R2_…plan.md:67`: `--loop-histories pinned` is an ordinary loop mode.
- The X-M1-ITEM27 hits only name the halt setting.

Also read: `READY_lo54.md` whole and `ATTACK_l115a.md` whole.

**Labels**

| Item here | Label |
|---|---|
| GAP 1, a stop during an approved practice retrain ends the workspace and records "interrupted" | NEW. The ending matches main's existing stop during an approval (`agents/watcher_loop.py:1692-1697`) |
| NIT 1, ordinary preflight checks named files | ALREADY RECORDED: `ATTACK_l115a.md` §1 (l102a GAP 5), §9 ("equal except for files a person names") |
| NIT 2, a STOP made under umask 0002 gets the tree-check message | NEW |
| NIT 3, item 17's list files three practice sites under NO_VERSION_VALUE | NEW. The made-up names in practice output are ALREADY RECORDED in READY's limits |
| NIT 4, READY's proof logs are in `/tmp` on another machine | ALREADY RECORDED: `ATTACK_l115a.md` NIT 4 |
| Points 1 to 7 | the questions of this brief |

No item changes a ruling.

**Not searched:** the host, SER8 archives, VM101 outside this worktree, the rigs, the private
repository, the owner's ruling files under `logs/`, the builder's `/tmp/lo54-*` logs (not in my
inputs), and the packages of items 16, 43, 47 and 61.

## Result

**BREAK 0, GAP 1, NIT 4.** Ordinary TFM with practice off: no changed line acts in an ordinary
workspace, with one exception that is already recorded (NIT 1). Nothing I found stops the practice
run in ordinary use. GAP 1 ends a workspace only when a person sets STOP during an approved retrain.

## Findings

### GAP 1. A STOP during an approved practice retrain ends the workspace, and the record says "interrupted"

- **Where.** `agents/watcher_loop.py:1489-1491`: in practice, `_halted()` now raises `PRACTICE_STOP`
  instead of returning True. It is called between steps at `:2036`.
- **The event.** A person approves a practice retrain (`--approve-loop`, or the replay fixture). They
  write `<workspace>/STOP` or item 45's flag while Step 3 runs.
- **What happens, by reading.**
  - Before Step 5 the refusal goes out of `approve()`. That function has only `try/finally` (`:2457-2501`).
  - `approval.json` stays `RUNNING` (`:2475-2479`).
  - The program prints `REFUSED PRACTICE_STOP` and exits 2. That part is correct.
  - The person removes STOP and starts again. `_reconcile_approval` sees a dead pid and turns
    `RUNNING` into `INTERRUPTED` (`:1651-1659`). With no seal, the cycle becomes `STOPPED interrupted`
    (`:1670-1672`).
  - From then on every start says `LATEST_CYCLE_STOPPED … interrupted; operator decides` (`:1556-1560`).
    The new-workspace advice appears only for `grade_without_decision`.
- **Compared with before.**
  - In main, and in practice before this round, the same stop returned `(False, step, "halt")`.
  - `approve` then wrote `A_FAILED` with `rc: "halt"`, and the cycle became `STOPPED step_failed`
    (`:2481-2485`, `:1694-1697`).
  - So the workspace ended before this round too. This round changes two things:
    - The record no longer shows that a stop caused it. It reads like a crash.
    - The message names no way out.
- **Hit rate.** No effect. This happens only on made-up draws, after a deliberate stop.
- **With practice off:** no. Main's `_halted` is unchanged (`:1492-1497`).
- **Smallest correction.** One line in READY's limits: "A stop during an approved practice retrain
  ends that workspace; start a new one." Optionally, two lines:
  - in `run_steps`, catch `PRACTICE_STOP` around `:2036` when `approval` is true, and
    `return False, step, "halt"` as main does;
  - extend the practice advice at `:1557` to the reasons `interrupted` and `step_failed`.
- **Settled only by a run:** RUNS WANTED R2.

### NIT 1. Ordinary preflight now checks the files a step is given, not the default names

- **Where.** `preflight_check.py:441-445,974-987,997-1009`, and `agents/watcher_agent.py:2697-2733`.
  This change has no practice gate.
- **The event.** An ordinary `--loop --loop-histories pinned` passes `train_history`,
  `holdout_history` and `lottery_data` as paths into the cycle (`agents/watcher_loop.py:1901-1903`).
  The same happens when a person names a file.
- **What changes.**
  - Steps 3 and 5 now check those files, not `train_history.json` in the working folder.
  - The preflight lines that list present and missing files change.
  - The result can change. Before, a missing default file was a HARD block (`watcher_agent.py:552-557`),
    even when the named file existed.
- **What does not change.** A run with the manifest defaults is unchanged: `named_step_inputs` is
  empty, so the old call runs. The defaults equal the preflight names:
  `agent_manifests/full_scoring.json` and `reinforcement.json`, `default_params`, against
  `preflight_check.py:430-438`.
- **Two other unconditional edits, both equivalent by reading.**
  - The manifest read moved ahead of preflight. Its log lines are held back, as before.
  - The null-defaults `TypeError` has the same words.
- **Practice needs this.** Practice runs with pinned histories (`scripts/practice/run_practice_loop.py:370`).
- **With practice off:** yes, in pinned mode and for named files. The change is in the right direction
  and matters little: on main the pinned loop stops at Step 3 anyway (X-ONE-DATASET R1:164).
- **Smallest correction.** One sentence in READY point 7: "Off is off except that preflight checks
  the named files." RUNS WANTED R1.

### NIT 2. A STOP file made under this account's umask is reported as a mode fault

- **Where.** `scripts/practice/run_practice_loop.py`:
  - `run()` calls `receivers()` at `:674`. That calls `check_tree` (`:309`), which refuses any
    group-writable entry (`:77`).
  - The stop look comes later, at `:684`. Mid-run, the `receivers` call at `:580` comes first in the same way.
- **The event.** This shell's umask is `0002`. `touch <ws>/STOP` makes a file with mode 0664.
- **What happens.** The refusal reads `workspace entry is writable by another account: <ws>/STOP`,
  not `PRACTICE_STOP`. It still exits 2 and writes nothing, so the stop holds.
  - The builder met this in a test fixture and changed the fixture to mode 0600 (READY,
    "Test and probe results"). The code was not changed.
  - The learner's own look at `:354` and WATCHER's at `watcher_agent.py:5681` come first, so they give
    `PRACTICE_STOP`.
- **With practice off:** no.
- **Smallest correction.** Move `loop.require_practice_running(out)` from `:684` to just after `:672` (the `checked_path` line)
  (one line moved). Or tell the person in READY to make STOP with mode 0600.

### NIT 3. Item 17's list files three practice sites under "no version value"

- **Where.** `tests/test_b140_loop_staged_name.py:788-799`. The test's comment at `:750-753` says the
  reasons go in item 17's READY.
- **What is wrong.**
  - `("require_practice_running", "PRACTICE_STOP")` prints `status.message`, which includes the text
    of the stop file. Main's own print of the same message, `("_halted", "self.out")`, is in COVERED (`:768`).
  - `("grade_practice_candidate", "PRACTICE_GRADE_FAILED")` prints `bad`. From `grade_not_counted`
    (`watcher_loop.py:1213-1236`), `bad` can carry the due-grade record.
  - `PRACTICE_GRADE_STATE` prints the reason string from `pin`.
  - READY says so itself ("may report practice details").
- **Why it is only a NIT.** None of these sites can be reached in an ordinary workspace:
  - `start` refuses a practice runner on a workspace with no practice marker (`:1467-1468`);
  - `grade_practice_candidate` is called only by the practice coordinator.
- **With practice off:** no.
- **Smallest correction.** Move those three keys to COVERED, or add one reason line where the test's
  comment points.

### NIT 4. READY's proof logs are in `/tmp` on another machine

- READY cites `/tmp/lo54-work/…` and `/tmp/lo54-*.log`. I could not check them, and a crash can wipe `/tmp`.
- **Smallest correction.** Copy the cited logs into the landing record's folder, with their sha256.

## The seven points

### 1. Off is off

**`agents/watcher_loop.py`.** Every practice branch is gated on `self.practice_request` or on
`"practice" in marker`:

- Gated on `self.practice_request`: `:1489`, `:1507`, `:1632`, `:1673`, `:1695`, `:1865`, `:2052`,
  `:2044`, `:2074`, `:2281`, `:2324`, `:2375`, `:2444`, `:2605`.
- Gated on the marker: `:1439`, `:1904`.

The marker of an ordinary workspace is a dict without `"practice"` (`load_workspace`, `:284`), so
each of these is skipped. The lines that also run in ordinary use give the same result there:

- `:1556-1560`: the text is byte for byte the same, `"{cycle} STOPPED {reason}; operator decides"`.
- `pin(candidate=None)` reads `self.ws.watch_pointer` (`:1771`).
- In `readback`, the step-6 events are filtered in the same order (`:2276-2278`). The checkpoint
  read is the same (`:2297`).
- `steps=dec["steps"]` (`:2489`) uses a key that `:2477` already reads.
- `main_entry` keeps the same calls and return values. The umask is changed only in practice (`:2607-2614`).
- `checkpoint_from_step5(practice=False)` is unchanged.

**The class default.** `practice_request = None` at `:1355` covers runners made without
`__init__`, such as item 45's test. In `start()`, `self.ws.marker` must exist for such a runner. The
attack's red test does not call `start()`.

**`agents/watcher_agent.py`.**

- The approve/reject block at `:5671-5689` acts only when the marker in the working folder has
  `"practice"`. `read_json` never raises (`watcher_loop.py:198-206`).
- For `run_step` see NIT 1. A run with defaults is unchanged.

**`preflight_check.py`.** See NIT 1. Only `check_step_inputs` reads the params (`check_all`, `:605`).

**`scripts/make_loop_workspace.py`.**

- `cmd_create`: no practice hook, so the same write.
- `write_json_atomic`: no hook, so the same.
- `cmd_publish`: the same marker and the same `_workspace_pool_contract` path. It adds a refusal for
  practice markers only.
- `cmd_import_checkpoint`:
  - with no `--survivors`, the same files are written;
  - the new refusal is for practice markers only;
  - the clean-up after a failure now removes `checkpoint_import/` only if this call made it.
    Before, it also removed one that another process made in a race after the existence check
    (`:434-435`). This is safer and is the same in every case without a race.
- The new `--survivors` option is used only by a person who names it.

**Exit codes.** For an ordinary workspace I found no changed exit code.

### 2. Both stop files

`require_practice_running` (`watcher_loop.py:377-383`) checks `<workspace>/STOP`, then
`probe_halt(None)`.

- Without `TFM_WATCHER_HALT_PATH`, `probe_halt(None)` is `/tmp/agent_halt`.
- With it, `probe_halt(None)` checks item 45's file and the legacy file (`kill_switch.py:134-156`).
- If both STOP files exist, the workspace file is reported.

The looks, all in practice:

| Where | When |
|---|---|
| `watcher_agent.py:5681` | `--approve-loop` and `--reject-loop` in a practice workspace, before `receivers` and before any claim |
| `watcher_loop.py:1440` | every `start()` in a practice workspace: loop, approve, reject, grading. Before the claim |
| `watcher_loop.py:1489` | `_halted()`: the loop's top (`:2339`), each step (`:2036`), before grading (`:1939`, a second look) |
| `run_practice_loop.py:684` | the coordinator, before its claim; after `receivers` (NIT 2) |
| `run_practice_loop.py:693` | the top of each round of `advance` |
| `run_practice_loop.py:633` | after the candidate grade, before release |
| `run_practice_loop.py:354` | the learner's own process, at entry |
| `run_practice_loop.py:343-344` | the learner gets `TFM_WATCHER_HALT_PATH` and `TFM_WATCHER_HALT_LEGACY`, so it reads the same item 45 file |

- **Inside the learner.** `configure_practice_watcher` points `config.halt_file` at the workspace STOP
  (`:386-389`), and the loop's `_halted` adds item 45's file.
- **What ordinary TFM gets.** Its look is unchanged: `_halted`, `watcher_loop.py:1492-1497`.
  - With `TFM_WATCHER_HALT_PATH` set, it is `probe_halt(config.halt_file)`.
  - Without it, it is whether `config.halt_file` exists. That file defaults to `default_halt_path()`
    (`watcher_agent.py:483`).
  - Ordinary TFM never reads a workspace STOP.
- **What a stop leaves.** A stop found at a look writes nothing new. The exception is GAP 1: the
  `RUNNING` approval record stays behind.

### 3. A kill inside Chapter 13

**After the grade line is written and before `c13_result.json` exists:**

- **Same process** (Chapter 13 fails or is killed). `grade()` returns `bad`. A second `reconcile`
  writes `STOPPED grade_without_decision` with the due grade (`:1587-1595`). It raises
  `PRACTICE_GRADE_INTERRUPTED: <cycle>: grade_without_decision; Start a new practice workspace with
  made-up draws and leave the old workspace as it is.` (`:1966-1970`).
- **Coordinator killed.** On restart, `reconcile` writes the same state, and the refusal at
  `:1942-1944` carries the same advice.
- **Every later start.** `LATEST_CYCLE_STOPPED … grade_without_decision; <same advice>` (`:1556-1560`).

**State.**

- The grade book keeps its one line.
- `cycle.json` is `STOPPED`.
- The coordinator's phase file stays `staged`.

**No draw is released after it.** `grade_candidate` raises before `k3.do_release`
(`run_practice_loop.py:632` against `:651`). On a later start the refusal comes again, before any
release. The advice tells the person not to cut the grade book, which closes l115a's double-count
path.

### 4. Step 5 gets Step 3's settings

- **The route.** Step 5's registered parameter `step2_config` (`agent_manifests/reinforcement.json:206`).
- **What is passed** (`watcher_loop.py:2053-2058`, practice only):
  - `step2_apply` stays as it is;
  - `step2_config` is `<workspace>/<full_scoring default config>`, which is `optimal_scorer_config.json`.
  - That is the file Step 3 reads in the same working folder.
- **The checks.** Step 5's loader resolves the pin and checks the rows and the Step 3 handoff
  (`meta_prediction_optimizer_anti_overfit.py:4727-4735`). The setup always writes `"step2_apply": "on"`
  (`run_practice_loop.py:251-252`).
- **Ordinary Step 5 from the loop.** `step_params = dict(params)` with nothing added (`:2051`). An
  ordinary marker has no `practice.step2_apply` (`:1904-1906`). So the command is the old one.

### 5. Item 17's list of thirteen

Each entry is harmless in an ordinary workspace, because none can be reached there (NIT 3 gives the
reasons).

| Entry | Can it be reached in an ordinary workspace? |
|---|---|
| `checkpoint_from_step5 / CHECKPOINT_MISMATCH` (the second site) | No: only with `practice=True` (`:1088`). Fixed text |
| `require_practice_running / PRACTICE_STOP` (replaces both earlier `PRACTICE_STOP` entries) | No: called only in practice. Prints the stop path and its text (NIT 3) |
| `start / PRACTICE_REQUEST_REQUIRED` | No: practice marker only. Fixed text |
| `start / PRACTICE_BINDING` ×3 | Only with a practice runner on an ordinary workspace, giving the fixed text "workspace lacks the practice marker". The other two need the practice marker |
| `start / PRACTICE_CANDIDATE_PENDING` | No. Fixed text |
| `_freeze / PRACTICE_BINDING` | No. Fixed text |
| `pin / PRACTICE_RELEASE_UNSETTLED` | No. Fixed text |
| `grade_practice_candidate` ×6 (INTERRUPTED 2, GRADE_STATE 2, AUDIT_REQUIRED 1, GRADE_FAILED 1) | No: the coordinator only. GRADE_STATE and GRADE_FAILED may carry practice details (NIT 3) |
| `run / PRACTICE_AUDIT_REQUIRED` | No. Fixed text |

The 13 entries of READY's table, counted as READY counts them, are all here. The two `PRACTICE_STOP`
entries are now one site.

### 6. The two test files refitted to round A

- `tests/test_attack_s467a_b143_b144.py:238` and `tests/test_why_report_flags.py:2019` each add
  `_lp54_undo(...)` ahead of `_b109_round_a_undo(...)`.
- `_lp54_undo` (`test_why_report_flags.py:2007-2013`) replaces the package's exact new lines with
  the old ones, and asserts exactly one match for each hunk.

**Could it hide a fault planted in round A?** By reading, no. It could only "repair" a planted
line if the fault produced exactly the package's own lines.

**What happens to a planted round A fault:**

- It stays in the text after `_lp54_undo`.
- Then `_b109_round_a_undo` fails its exactly-one-match assert (`:1588`).
- If the fault is in a context line that both share, `_lp54_undo` fails its own assert first.
- Otherwise the final comparison fails:
  - `== base` in `test_hold_c4_undo_gives_the_base_watcher_exactly`;
  - the method comparison in `test_argv_builders_unchanged`.

So a planted fault of round A still turns both files red.

**Unchanged.** `_b109_round_a_undo` returns early when `def _loopback_run_start(` is missing
(`:1583`). The later comparisons still catch that case.

### 7. GAP 1 to 5 of `ATTACK_l115a.md`

| Attack finding | Now | By which lines |
|---|---|---|
| GAP 1, item 45's test and item 17's list go red | **Closed** | `watcher_loop.py:1355`; `tests/test_b140_loop_staged_name.py:787-799`. READY reports 59 and 35 passed |
| GAP 2, a kill inside Chapter 13 stops the stream with no advice | **Closed as a stated stop.** The stream still ends; the message now names the way out, also on every later start | `watcher_loop.py:368-370,1556-1560,1942-1944,1966-1970`; test `:1165` |
| GAP 3, Step 5 would refuse Step 3's rows | **Closed in the command**; a real Step 5 is unproved (stated) | `watcher_loop.py:2053-2058`; `reinforcement.json:206`; test `:1125` |
| GAP 4, main's stop does not stop practice | **Closed** | `watcher_loop.py:377-383,1440,1489-1491`; `watcher_agent.py:5681`; `run_practice_loop.py:343-344,354,633,684,693`; tests `:974,1050,1189,1206` |
| GAP 5, faults F01, F04 and F13 not caught | **Closed for the three named**: `test_F01…` `:1068`, `test_F13…` `:1087`, `test_F04…` `:1104` | The other uncaught ones of l115a §13 are mostly second checks behind another check. READY does not claim them |

## RUNS WANTED

**R1. NIT 1: ordinary preflight with pinned histories, on base and on the built tree.**

On the other machine, in a scratch clone of each tree, run with `python3 -I`. The probe touches no
real file.

```python
import os, sys, tempfile, json
sys.path.insert(0, sys.argv[1])            # the tree: base 7569cf9, or base + package_lo54.diff
from preflight_check import PreflightChecker
d = tempfile.mkdtemp(); os.chdir(d)
for n in ("bidirectional_survivors_binary.npz", "optimal_scorer_config.json"):
    open(n, "w").close()                   # defaults present; train/holdout defaults absent
os.mkdir("cyc"); [open(f"cyc/{n}", "w").close() for n in ("train.json", "holdout.json")]
p = {"train_history": f"{d}/cyc/train.json", "holdout_history": f"{d}/cyc/holdout.json",
     "lottery_data": f"{d}/cyc/train.json"}
c = PreflightChecker()
for step in (3, 5):
    try:
        r = c.check_step_inputs(step, p)
    except TypeError:
        r = c.check_step_inputs(step)       # base may not take the names
    print(step, json.dumps(r, sort_keys=True))
```

Expected by reading:

- On base, Step 3 is missing `train_history.json` and `holdout_history.json`.
- On the built tree, Step 3 has every file present.
- Step 5 differs in the same way for `lottery_data`.

**R2. GAP 1: a STOP between Step 3 and Step 5 of an approved practice retrain.**

On the built tree, in a scratch copy of `tests/test_practice_loop_item54.py`, add one test. Base it
on `test_four_draws_are_counted_before_release` (`:785`) with `holdout=2` and the approval fixture
that the package's approved-retrain test uses:

- In `stand_in`'s watcher, Step 3 writes `out/"STOP"` with mode 0600.
- Run `runner.main(args)` and expect 2.
- Unlink STOP and run `runner.main(args)` again.
- Print the second stderr, and print `approval.json` and `cycle.json` of the newest `loop_runs/cyc_*`.

Run it with `pytest -q -k <name> --basetemp=<worktree>/.pt` alone, CPU only.

Expected by reading:

- The first run gives `PRACTICE_STOP`, and `approval.json` stays `RUNNING`.
- The second run gives `STOPPED interrupted` and `LATEST_CYCLE_STOPPED …; operator decides`.

The other points were settled by reading.

## Files

- `READ_l135a.md`: this file.
- `SHA256SUMS`: its hash.

The package was applied to this worktree only to read it, and was reversed afterwards. Nothing
else was written.
