# READ l148a: item 54, the text after its last pass (Codex lr54)

Reader: l148a. I wrote none of this package. Reading only. I ran no program of this repository,
no test, and no Python that imports it. The only Python I ran was `python3 -I -c` with `json`
alone, to print two tracked manifests' `default_params`.

Base: `7fae29648eab5f11c42344920dd681589cc55c6a`. `git rev-parse --short=7 HEAD` printed `7fae296`.

## Prior record

**Inputs.** In `~/l148a_inputs`, `sha256sum -c --quiet SHA256SUMS_lead` exited 0 with no output.
`git apply --check` and then `git apply` of `package_lr54.diff` exited 0 in this worktree. The
sha256 of all 16 built paths equals READY's list (first 12 hex digits checked for each file). I read
`delta_since_lo54.diff` whole for the program files and the two test files that are not the
practice test. I read `READY_lr54.md`, `REFUSALS.md` and `PRACTICE_RUN_PAGE.md` whole, and the
findings part of `READ_l135a.md`.

**Searches**, run in this worktree at `7fae296` with the package applied:

1. `/bin/grep -rlEi 'item 54|ITEM54|practice.loop|run_practice_loop|TFM_EXECUTION_SET_NODES|partial set|declared_nodes'`
   over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_*
   docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange`.
   Three files hit. I read the lines around each hit.
2. `/bin/grep -nEi 'item 59|ITEM59'` over `docs/TODO_CONSOLIDATED.md docs/exchange docs/BACKLOG.md
   docs/LEADS.md`, and `/bin/grep -rln -i 'item 59'` over `docs/`. Only one hit:
   `docs/drafts/m1_item45_landing_set_s799a/READY_i45_land.md:220`, a ledger-order note.
3. Code reads by `grep -n` and `sed -n` line ranges in the built files named in each finding.

**What the hits say:**

- `docs/CHAPTER_1_WINDOW_OPTIMIZER.md:1437`: `--execution-set-nodes` is how a partial fleet is
  declared, explicitly, frozen before the run.
- `docs/exchange/from_beta/X-ITEM6-PLAN_R3_BETA_REVIEW.md:45`: a partial set must be explicit; WATCHER
  and the CLI use the same resolver.
- `docs/exchange/to_beta/X-M1-ITEM47_R1_…rig_power_on.md:113,130,189`: item 47 already records its
  clash with item 54 in `watcher_agent.py` (the `check_all(step, …)` line) and in
  `tests/test_why_report_flags.py`, and the order of those two landings.
- `READ_l135a.md`: GAP 1 (stop during an approved retrain), NIT 1 (preflight reads named files),
  NIT 2 (STOP made under umask 0002), NIT 3 (item 17 list), NIT 4 (proof logs in `/tmp`).

**Labels**

| Item here | Label |
|---|---|
| GAP 1, the owner and mode checks went and nobody does them now | NEW |
| GAP 2, `set -euo pipefail` typed into the operator's shell closes it at the first nonzero exit | NEW |
| NIT 1, `$B` is under `/tmp` and the venv line is gone | NEW (same kind as l135a NIT 4) |
| NIT 2, the candidate-rows check now runs at release, after the grade | NEW |
| NIT 3, a partial frozen set in ordinary WATCHER now runs Steps 2-3 instead of refusing | NEW. The refusal itself is ALREADY RECORDED (`REFUSALS.md` F1) |
| NIT 4, READY places the approved retrain between the 6th release and 7th seal; the fixture puts it after the 7th release | NEW |
| Preflight reads named files in ordinary pinned runs | ALREADY RECORDED (l135a NIT 1) |
| l135a GAP 1 and NIT 2 | ALREADY RECORDED; closed by this pass (points 2 and 1 below) |

No item changes a ruling.

**Not searched:** the host, SER8 archives, VM101 outside this worktree, the rigs, the private
repository, the owner's ruling files under `logs/`, the builder's `/tmp/lr54` files, the earlier
inputs named in READY (`inputs_launcher/…`, not in my inputs), and **item 59's package** (not in my
inputs and not in the repository). So point 6 is answered from item 54's side only.

## Result

**BREAK 0, GAP 2, NIT 4.** Nothing I found stops the first practice run in the code. One command
pattern in READY would fail as typed (GAP 2). It has a one-line correction.

## Findings

### GAP 1. The owner and mode checks went, and nobody does that work now

- **What went.** `protected()` (every parent of the workspace and the private folder: owned by root
  or this account, not group- or other-writable unless sticky; and `$W`, `$P` themselves mode 0700),
  called in `setup` and `run`. And in `check_tree`, the per-entry test "owned by this account and not
  group- or other-writable" (`scripts/practice/run_practice_loop.py:58-70` now).
- **Who does it now.** Nobody. `check_tree` still refuses links and special files. Setup still
  makes `$P` with `mkdir(mode=0o700)` under umask 077 (`:171`, `:660`). The learner is the same
  account as the runner, so these checks never kept the truth from the learner. That is done by
  separate folders (`learner_isolation: separate_folders`, `:528`).
- **What is lost.** Protection against a second local account that can write a parent folder or a
  workspace file. On VM101 with one working account and made-up draws, this does not matter.
- **Good side.** l135a NIT 2 is gone: a STOP file made with mode 0664 now reads as `PRACTICE_STOP`.
- **Hit rate:** no effect. **Practice off:** not reached.
- **Smallest correction.** None needed for tonight. One line in READY's limits: "Practice trusts
  every local account that can write its folders."

### GAP 2. `set -euo pipefail` in a typed session closes the operator's shell

- **Where.** READY, "First practice run", first block, line 1. The blocks are meant for one
  interactive shell ("start the local worker in the same shell and wait for Step 1").
- **What happens.** In an interactive bash, `set -e` exits the shell on any failing command.
  - `ss -ltn | grep :5700` returns 1 until the port listens. With `pipefail`, the shell exits. The
    terminal or ssh session closes. `$B`, `$L`, `$W`, `$P` and `step1_pid` are lost.
  - Step 1 keeps running under `nohup`, but `wait "$step1_pid"` in a new shell fails ("not a child
    of this shell").
  - Later, any `[practice] REFUSED …` (exit 2) from `run_practice` also closes the shell, and the
    reason scrolls away with it.
- **Correction.** Do not type `set -euo pipefail` into the session (keep `set -u` if wanted). Wait
  for the port with `until ss -ltn | grep -q ':5700 '; do sleep 2; done`. The worker must then start
  within 180 s of the port listening (`DEFAULT_WORKER_ADMISSION_TIMEOUT`,
  `miner/range_miner_coordinator.py:417`).
- **Hit rate:** no effect.

### NIT 1. `$B` is under `/tmp`, and the venv line is gone

- READY uses `B=/tmp/practice-lr54-first`. A crash or reboot can wipe `/tmp`, and the record of the
  first run would go with it. The l140a page used `/home/michael/practice_l140a`.
- READY says "its usual Step 1–6 environment" but drops the page's
  `source ~/venvs/torch/bin/activate`. Without it, `python3` may lack numpy and torch.
- **Correction.** `B=/home/michael/practice_lr54_first`, and put the `source` line first.

### NIT 2. The candidate-rows check now runs at release, after the grade

- **What went** (`advance`, before grading): the candidate keeps every released row, adds exactly
  the target, and its notes name `practice:<stream>` and a K3 stage run id.
- **Who does it now.**
  - The runner still checks predecessor, last draw = target, and record count + 1 (`:567-572`).
  - K3 refuses a candidate that does not keep every released row (`scripts/stage_release.py:603-611`),
    at release.
  - Nobody checks the `notes` fields. K3 is the only writer of the candidate, under the runner's claim.
- **Effect.** Only with tampering: a grade line could be written before the release refuses.
- **Correction.** None needed. A limit.

### NIT 3. Ordinary WATCHER with a partial frozen set now runs Steps 2-3 on that set

- **Where.** `agents/watcher_agent.py:3898,3903-3904` and `step23_endpoints.py:142-145`. These lines
  have no practice gate.
- **Before.** A WATCHER run whose frozen set was partial handed down a set id that the child,
  resolving the full fleet, could not match: Steps 2-3 refused with rc 2 (`REFUSALS.md` F1).
- **Now.** The child resolves the same subset and runs on it. With the whole fleet, nothing is
  handed down beyond what it was before, and the child resolves exactly as before.
- **Effect.** A refusal becomes the run that WATCHER's set asked for. Consistent with the s45f rule
  "Steps 2-3 run only on WATCHER's set".
- **Correction.** One sentence in READY point 5: "Off is off except: preflight checks named files
  (l135a NIT 1), and a partial frozen set now reaches Steps 2-3."

### NIT 4. When the operator will see "waiting for approval"

- The fixture names `2021-01-31 midday`. I checked: start `2020-01-01`, 400 days, so the last day is
  `2021-02-03`; the 14 held draws are `2021-01-28` to `2021-02-03`; `2021-01-31 midday` is the 7th.
- The request is made in the cycle that graded draw 7. So the wait comes **after the 7th release,
  before the 8th seal**. READY's point 6 says the stand-in retrain ran "between the sixth release and
  seventh seal". That is the test's fixture, not this one.
- **Correction.** None in code. Tell the operator to expect seven `[practice] released` lines first.

## The six points

### 1. What was taken out, and what does its work now

| Taken out | Who does it now | Lost? |
|---|---|---|
| `protected()` on parents of `$W`, `$P` (setup) and on `$W`, `$P` 0700 (run) | Nobody. Setup makes `$P` 0700 itself | Yes, GAP 1 (a limit) |
| `check_tree` owner / writable per entry | Nobody. Links and special files are still refused (`:58-70`) | Yes, GAP 1 |
| `generator.check_output_dirs` in `generate` | `write_practice` calls it first (`practice_streams.py:835`) | No |
| Manifest identity, re-hash of each written file | `write_practice` writes with `O_EXCL` into fresh private folders in the same process, and returns the manifest it wrote (`:826-875`) | No |
| `validate_dataset` of prefix and full stream | `write_practice:841` (prefix); `build_practice:572` (full) | No |
| prefix / holdout split agreement | `write_practice` makes both from one `split_published` (`:840`); keys from the manifest (`run_practice_loop.py:147`). Contiguity check kept (`:148-152`). `total` = rows + keys, equal to the full count because the split is a partition | No |
| Lineage check in `current_pointer` | `LoopRunner.start`, practice: current lineage and, when grading, candidate lineage and predecessor (`agents/watcher_loop.py:1451,1460-1462`). It runs before the learner's or grader's claim | No |
| **The look at the last grade** (`practice_pregrade` before dispatch) | `pin` for every new cycle (`watcher_loop.py:1865-1868`), `_drive` on resume (`:2381-2385`), the approval preamble (`:2450-2452`). All before any step | No |
| Candidate keeps released rows; `notes` identity | K3 release (`stage_release.py:603-611`); notes: nobody | NIT 2 |
| **Second reading of the release receipt** | K3 re-reads the pointer after the move and refuses on a mismatch (`stage_release.py:778-780`). The next cycle's `pin` then requires the matching `released` line through `practice_pregrade`. The next `advance` requires `phase.candidate == current` (`run_practice_loop.py:520`). After the 14th draw no pin follows; nothing learns from it | No |

**Answer.** Yes, one kind went whose work nobody does: the owner and mode checks (GAP 1). It does not
matter on VM101 tonight.

### 2. A stop during an approved retrain

- **Written as main.** `run_steps` checks before each step (`watcher_loop.py:2036-2043`). In an
  approval, `PRACTICE_STOP` is caught and returns `(False, step, "halt")`, as main's `_halted` does.
  `approve` writes `A_FAILED` with `rc: "halt"` (`:2486-2494`). `_reconcile_approval` makes the cycle
  `STOPPED step_failed` (`:1694-1697`; practice also when sealed). That is main's record. l135a GAP 1
  is closed.
- **What he reads.** `[LOOP] PRACTICE_STOP: <the stop message>`, then
  `[LOOP] cyc_… STOPPED step_failed`, exit 1. After he removes STOP and runs again:
  `[practice] REFUSED practice WATCHER stopped: step_failed. Start a new practice workspace with
  made-up draws and leave the old workspace as it is.` (`run_practice_loop.py:362`). A direct WATCHER
  start shows the same advice (`watcher_loop.py:1557`).
- **Can a stop be lost elsewhere?** No.
  - A STOP while a step's child runs is seen at the next step, or at the next start. Main does the
    same: `run_step` has no halt check inside.
  - Outside an approval, `PRACTICE_STOP` is raised, not recorded. The runner exits 2 and the cycle
    can be resumed. It is not lost.
  - The runner checks before its claim, before each draw and after each grade (`:625,634,587`). The
    learner checks at entry (`:324`). WATCHER checks before `--approve-loop` (`watcher_agent.py:5684`).
  - The gate path at `watcher_loop.py:2158` is not reachable in practice: `start` refuses gate settings.

### 3. The smaller set of machines

- **Whole fleet, byte for byte?** Yes. `xs.partial` is false, so no node list is handed down. An
  inherited `TFM_EXECUTION_SET_NODES` is removed (`watcher_agent.py:3898`). The child reads the list
  only when a set id was handed down (`step23_endpoints.py:142`), so `declared_nodes=None`, as before.
- **Partial set.** `node_ids()` gives `node_id`s in the declared order (`execution_set.py:205`). The
  resolver selects in that order (`:591-606`). So the child's set id equals the frozen one.
- **Other callers.** `_hand_down_rig_profile`: only `_run_step_streaming`, Steps 2 and 3
  (`watcher_agent.py:3929-3930`). `resolve_for_steps23`: `step23_endpoints.py:231` (its CLI),
  `scripts_coordinator.py:2089`, `gpu_cleanup.py:149`, `run_scorer_meta_optimizer.sh:512`. All read the
  same environment, so under WATCHER they all get the same subset. No other file reads
  `TFM_EXECUTION_SET_NODES`.
- **Step 3 with this machine only, to its end.** None of it still wants a rig.
  - `:248` profile: resolves the subset; the set-id check passes.
  - `:265` preload: `step23_endpoints.py hosts` prints `localhost` only.
  - `:329` `remote-hosts`: empty. `:555` copy loop and `:919` pull loop do nothing.
  - `:609-640` dispatch config (apply on): localhost only.
  - Phase 3: `scripts_coordinator.py` resolves the subset and filters the nodes (`:670-672`).
  - The history re-check and the decision accept localhost (`utils/step3_results.py:108,159`).
  - The off-only history guard (`:225-232`) is skipped: practice Step 3 is an apply-on run (marker
    `step2_apply: on`; both manifests declare `step2_apply`).

### 4. The commands in READY, as typed

| Command | Against the code | Fails? |
|---|---|---|
| `set -euo pipefail` (typed) | Closes the shell at the first nonzero exit | **Yes, GAP 2.** Drop it; use the `until` loop for the port |
| `B=/tmp/…`, `mkdir -m 0700` | Works. `/tmp` can be wiped | NIT 1 |
| `git clone`, optional `git apply` | Setup copies the six program files from `$L` (`:205-211`), so `$L` must hold the package | No |
| `practice_streams.py --spec --workspace --truth-dir --holdout` | Flags exist (`practice_streams.py:880-888`); folders inside `$L/data`, not real-stream names | No |
| Step 1 | All flags exist (`window_optimizer.py:2069-2282`). Localhost-only set: no provisioning manifest needed (`miner/dataset_authority.py:1683`) | No |
| Port, then worker | Right order. A worker started first gets a refused connect and exits (`range_miner_worker.py:2343-2344`). Start it within 180 s | No |
| Steps 2, 3, 5 by hand | Flags exist. Steps 2-3 use the rigs (hand run, full fleet) | No |
| `M=…`, `proof.json`, `S=…`, `install` | Matches setup's proof keys and its one-link rule | No |
| `setup … --survivors "$S"` | Derives both histories (`:227`). Finds the Step 2 pair beside `--scored` and checks the pin against the installed NPZ (`:228-233`) | No |
| Fixture, date `2021-01-31 midday` | The 7th held draw (checked) | No (NIT 4: wait after the 7th release) |
| `cd "$W"`, `run_practice` | Uses `$W`'s program copy; exit 0 at "waiting" | No |
| `CYCLE` | Printed as `[practice] waiting for approval: <cycle_id> request lr54-r1` (`:390`), not redacted. `--approve-loop` wants that folder name (`watcher_loop.py:2423-2425`) | No |
| `python3 agents/watcher_agent.py --approve-loop "$CYCLE" --request-id lr54-r1` | From `$W`: program inside the workspace (`watcher_agent.py:5677-5682`) and cwd = workspace (`watcher_loop.py:2442`) | No |
| Optional `install … "$W/"` | 0600, one link: passes `check_tree` | No |

**Commands that would fail: 1** (the typed `set -euo pipefail`, seen first at `ss -ltn | grep :5700`).

### 5. Ordinary TFM without a practice marker

| File | Changed lines | With no practice marker |
|---|---|---|
| `agents/watcher_loop.py` | All practice branches | Gated on `practice_request` or the marker; same as l135a point 1. New this pass: `:1557` gives `"operator decides"` as before; `:2036-2043` re-raises every refusal outside a practice approval, and ordinary `_halted` raises none |
| `agents/watcher_agent.py` | Preflight block `:2693-2773` | l135a NIT 1 (ALREADY RECORDED): pinned runs and named files are checked by name |
| | Approve block `:5671-5694` | Only when the cwd marker has `practice` |
| | Hand-down `:3898,3903-3904` | Whole fleet: unchanged. Partial frozen set: Steps 2-3 now run on it (NIT 3) |
| `step23_endpoints.py` | `:142-145`, docstring | Hand run: unchanged (no set id). Whole fleet under WATCHER: unchanged |
| `preflight_check.py` | Named inputs | l135a NIT 1 |
| `scripts/make_loop_workspace.py` | Practice hooks, `--survivors` | Not changed since lo54; l135a point 1: same files with no `--survivors`; refusals for practice markers only |

**Answer.** Every run that worked before behaves as before. Two narrow changes, both from a wrong
check or a refusal to the intended run: l135a NIT 1 and NIT 3 here.

### 6. Where item 54 meets item 59

I do not have item 59's package. From item 54's side:

- `agents/watcher_agent.py`: item 54 adds lines at `:89`, `:2566-2580`, `:2693-2773`,
  `:3898,3903-3904` and `:5671-5694`.
- `tests/test_why_report_flags.py` (`LP54_HUNKS`, `:1875-2021`): `_lp54_undo` matches each hunk by
  its full text, context lines included, and requires exactly one match (`:2023-2028`). Line numbers in
  the `@@` headers are not used (`_patch_hunks`, `:555-566`). So item 59 breaks this test only if it
  edits a line inside one of those hunks, such as `_hand_down_rig_profile` around `:3895-3907`. The two
  lines this pass added (`env.pop(...)`, `if xs.partial: …`) sit in the hunk `@@ -3877,10 +3895,13 @@`.
- `tests/test_b140_loop_staged_name.py` (`COVERED`, `NO_VERSION_VALUE`, `:752-800`): counts per
  function and code. Item 59 breaks it only if it adds a print or refusal site in the same function,
  for example another `self.out` in `run_steps`.
- **Settled only by a run:** R3 below.

## One row per point

| Point | Result |
|---|---|
| 1 What was taken out | All but the owner and mode checks are done elsewhere, by line; those go undone (GAP 1, a limit) |
| 2 Stop during an approved retrain | As main: `A_FAILED rc halt`, `STOPPED step_failed`, new-workspace advice; no stop lost |
| 3 Smaller set of machines | Whole fleet unchanged; subset resolves to the same id; Step 3 wants no rig |
| 4 Commands | 1 fails as typed (GAP 2), one-line correction; NIT 1, NIT 4 |
| 5 Ordinary TFM | Unchanged where it worked; NIT 3 and l135a NIT 1 |
| 6 Item 59 | Item 59 not read; touch points named from item 54's side |

## RUNS WANTED

- **R1. The first practice run**, owner's, with GAP 2's correction: rows as READY, `$B` in
  `/home/michael`. It settles real Step 3 and Step 5 on VM101 alone in an approved retrain, which
  READY tested only with stand-ins.
- **R2. A stop during an approved retrain** on made-up draws: STOP after Step 3 starts. Expect
  `PRACTICE_STOP`, `STOPPED step_failed`, then the new-workspace advice.
- **R3. After items 54 and 59 both land, in either order:** `tests/test_why_report_flags.py` and
  `tests/test_b140_loop_staged_name.py` alone, in a fresh clone.
- **R4.** The learner runs Step 6 with only `PATH` and the GPU and halt variables
  (`run_practice_loop.py:312-316`, unchanged this pass). R1 settles whether real Step 6 runs there.

Nothing here measures hit rate. TFM is judged only by whether its pools hit more often than k/1000
on draws the sieve never saw.
