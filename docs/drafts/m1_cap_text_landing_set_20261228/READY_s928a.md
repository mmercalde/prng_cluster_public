# READY s928a: one Telegram text when WATCHER stops approving retrains

**Line count, as the brief asks, with the reason.** The brief said to stop and explain if this went over 25 program
lines. Under `agents/` the diff adds 27 lines that are not blank, not comments and not docstrings. 3 of those 27
rewrite lines that already exist: the `with claim(...)` line, the `def process(` signature (now two lines), and
`halted=halted,`. That leaves 24 new program lines. I did not squeeze them further: the only way would be lines over
120 characters.

Base: 9691f25ce190afaf4a60a8361cef4758ec5ded0d (first command printed `9691f25`)
Proof and scratch folders: `/tmp/s928a_work` (the base, new and fresh archive trees, the private git index and
objects, the guard, the logs). It was removed at the end of the job. The log tails are kept in `logs/` here.
Inputs: `sha256sum -c --quiet SHA256SUMS_lead` in `~/s928a_inputs`: no output, rc 0 (all match).

## Prior record

Searches run, with their scope:
- `grep -rlnE "CAP_REACHED|cap_notified|three retrains|three-retrains"` over `docs/PROJECT_FILE_CATALOG.md`,
  `docs/TB_RULING_*`, `docs/TB_RULING_REQUEST_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`,
  `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md` and `docs/exchange/`. Hits:
  `docs/exchange/from_gemini/X-M1-ITEM25_R1_GEMINI_REVIEW.md` and `X-M1-ITEM59_R2_GEMINI_REVIEW.md` (item 25, the
  approver). `docs/exchange/from_beta/X-FETCH-TRANSPORT_R1_BETA_REVIEW.md` is a different cap: the scraper's
  `RUN_CAP_REACHED`.
- `grep -n "^| B129" docs/TODO_CONSOLIDATED.md` found row B129 at line 530: "after N self-started retrains in a row
  with no counted hit ... until then it asks a person once and keeps grading, no halt file. Q4 N = 3 and a cooldown
  of 3 graded draws".
- `grep -rnE "Telegram text and a log line|one Telegram text" docs/` found nothing outside this folder.
- Code: `agents/watcher_trigger_approval.py` (`_cap_notice`, `_publish`, `process`), `agents/watcher_dispatch.py`
  (`_trigger_approval`), `agents/watcher_agent.py` (`notify_telegram`, `safe_text`, `_tg_finish`,
  `build_step_message`, the `--step1-search-open` texts at lines 3430 and 4916).

Items:
- Asking a person once at the limit, while grading goes on: **ALREADY RECORDED** (B129, line 530). The notice
  `CAP_REACHED` and `cap_notified` are already built.
- The Telegram text at the limit: **NEW** (the gap the brief names). Nothing in the repository sends it.
- Changes a ruling: none.

Not searched: the host, the ser8 archives, the private repository, project files outside the repository, and
`logs/e2e_session/OWNER_RULING_*.txt` (git-ignored). The 2026-12-24 10:04 AM ruling is taken from the brief.

## What TFM can do now that it could not before, and what turns it on

When WATCHER's approver reaches the three-retrains limit, the owner's phone now gets one Telegram text. Before this
package there was only a notice in the approver's state file and a warning line in the log, and nobody was told.
The text names the run. It says three retrains in a row went without a hit in the pool that counts, that WATCHER
approves no more retrains until a counted hit, that predicting and grading go on, and the command that opens a new
search (`watcher_agent.py --step1-search-open`). In a practice run it says "(practice run, made-up draws)".

**What turns it on:** nothing new. The text exists only where the limit can be reached, which is where
`trigger_approver.retrain` is `watcher` (shipped at `person`). In a practice workspace set to `watcher`, it works
from the first limit reached after landing.

Example (from the test, run name made up):
```
[WATCHER][RETRAIN CAP][ACTION REQUIRED] run test_cap_sends_one_text0
3 retrains in a row without a hit in the pool that counts.
WATCHER approves no more retrains until a counted hit. Predicting and grading go on.
A person opens a new search with watcher_agent.py --step1-search-open
```

## The change

- `agents/watcher_trigger_approval.py`:
  - New `_cap_texts(directory, notify)`, a context manager placed just above `process` (about line 1114).
  - `process(..., notify=None)`: the new argument, off by default.
  - `with claim(root) as directory, _cap_texts(directory, notify):` replaces the old `with claim(...)` line.
  - When a sender is given, `_cap_texts` counts the saved notices when the look starts. When the look ends, even on
    an error, it reads the **saved** state again and calls the sender once for each `CAP_REACHED` notice saved during
    this look. Any error in that read or in the sender is caught and logged as
    `Trigger approval CAP_REACHED text not sent: ...`.
  - With `notify=None` nothing extra is read, so callers without a sender behave exactly as before.
- `agents/watcher_dispatch.py`, `_trigger_approval`:
  - New inner `cap_text(notice)`, passed as `notify=cap_text`.
  - It imports `agents.watcher_agent` when it is called and uses `WA.notify_telegram(WA.safe_text(...))`, so a test's
    stand-in for `watcher_agent.notify_telegram` is the sender that gets used.
  - "Practice" means `_trigger_approval` was called with `practice=` set, which only the practice loop does
    (`agents/watcher_loop.py:3586`).

## The points, one by one

1. **Exactly one text each time the limit is reached. Done.**
   - Only notices saved during this look are sent (`[start:]`), so a later look, a second request or a restart (a new
     WATCHER object, the same saved state) sends nothing.
   - After a counted hit `cap_notified` resets (existing code), so three more retrains without a hit give a new
     notice and one new text.
   - Test: `tests/test_watcher_trigger_approval.py::test_cap_sends_one_text` covers the first limit, the next look,
     a refused request, a restart, then a hit and three more retrains, giving 2 notices and 2 texts.
   - Whole road: `tests/test_practice_loop_item54.py::test_the_cap_sends_one_practice_text` (next to
     `test_three_refused_retrains_reach_the_cap`). Two `CAP_REACHED` cycles, one text.
2. **The state is saved first, then the text goes, and a failed text changes nothing. Done.**
   - The text is built from the notice read back from `state.json`.
   - Test: `test_cap_text_that_raises_changes_nothing`. The sender checks that `CAP_REACHED` is already in the saved
     state, then raises. Result: `process` still returns `COMPLETED`, there are still 3 launches, the error line is
     logged, the next look gives `CAP_REACHED`, and there is no second try.
   - Limit: if the process is killed between the save and the send, the text is lost; the notice and its log line
     stay (below).
3. **The text in plain words. Done.**
   - It names the run as `build_step_message` does (`run <basename of the working folder>`), and `_tg_finish` caps
     the length.
   - It has no draw id, no stream id and no file name. Tests: the words are checked in `test_cap_sends_one_text`, and
     a check that no `YYYY-MM-DD` appears is in the item54 case.
4. **A practice run says it is practice. Done.**
   - Tests: the item54 case, and the last part of `test_cap_text_never_at_person`.
   - Limit: see below.
5. **At `person`, and for every other notice, nothing changes. Done.**
   - At `person`, `_trigger_approval` returns before `process`, or `process` returns before its claim, so no sender is
     reached. `_cap_texts` acts only on `CAP_REACHED`.
   - Test: `test_cap_text_never_at_person`. Also, every existing case in the five files run passes unchanged (below).
6. **No test may ever send a real text. Done.** The list is below.
   - Guard: every test run had a folder first on `PATH` whose `cluster_notify.sh` only writes a line, and a
     `sitecustomize.py` on `PYTHONPATH` with an audit hook. The hook logs and **refuses** any `subprocess.Popen`,
     exec, spawn or open whose first arguments name `cluster_notify` outside the guard folder.
   - At the end the hook's log did not exist, so the real path was never opened or started. The PATH stand-in was
     never called either: every text went to Python stand-ins.
   - A probe afterwards, Popen of `/tmp/s928a_work/no_such_dir/cluster_notify.sh`, was refused and logged by the
     hook, which shows it was live (`logs/guard_probe.log`).

### Tests that can reach `CAP_REACHED` through a real WATCHER object or `_trigger_approval`, and their sender

| Test file | Route | Sender |
|---|---|---|
| `tests/test_watcher_trigger_approval.py` | fixture `rig`: `_scan_watcher_requests` / `process_chapter_13_request` -> `_trigger_approval` | **added by this package**: `watcher_agent.notify_telegram` is replaced with `texts.append` in `rig`. There was none before. Its five tests without `rig` do not call the approver. |
| `tests/test_practice_loop_item54.py` | `played` -> practice loop -> `WD._trigger_approval(..., practice=...)` | `played` replaces `watcher_agent.notify_telegram` with `lambda *a: None` (line 1653). The new case puts its own list in its place. The cases at 1950/1955 replace `approval.process` entirely. |
| `tests/test_practice_random_control.py`, `tests/test_loop_attribution.py` | `practice.played(...)` | `played`'s stand-in |
| `tests/test_practice_loop_aligned_s911a.py` | `loop` -> `t54.played` | `played`'s stand-in. It puts back only `verify_step6_bundle` and `ordering_from_value_scores`. Its child process (`subprocess.run([sys.executable, __file__])`) runs only `step3(...)`, never the approver. |
| `tests/test_retrain_histories.py` | fixture `retrain` / `checked` -> `_scan_watcher_requests` | `wa.notify_telegram` replaced (line 75) |
| `tests/test_why_report_flags.py` | WATCHER with patches | `notify_telegram` replaced with a list (line 352) |
| `tests/test_watcher_dispatch_nollm_notify.py` | `process_chapter_13_request` with a `selfplay_retrain` request only | it never reaches the approver; `Popen` is replaced with `TgRecorder` anyway |

## New stops or refusals

None. No decision, exit code or file changes. The one new log line is
`Trigger approval CAP_REACHED text not sent: <error>`, at error level, which the operator sees in the WATCHER log.

## Limits, plainly

- A kill between saving `CAP_REACHED` and sending the text loses the text. The notice in `state.json` and its
  warning log line stay. A later look does not send it.
- `notify_telegram` is best effort. If `cluster_notify.sh` fails after it has started, that is not seen (as with
  every other text).
- "Practice" comes from the caller: the practice loop passes `practice=`. If the limit were reached in a practice
  workspace through the daemon or `--process-requests` route instead of the practice loop, the text would not say
  practice. In practice runs the loop handles the requests.
- If the approver's state cannot be read when a look starts, that look sends no text. That look fails with
  `APPROVAL_UNAVAILABLE` anyway.
- The text is sent while the approver's claim is held. `Popen` does not wait for the script, so this costs
  milliseconds.

## Lines by file (`git diff --numstat`)

| File | Added | Removed |
|---|---|---|
| `agents/watcher_dispatch.py` | 10 | 1 |
| `agents/watcher_trigger_approval.py` | 21 | 2 |
| `tests/test_practice_loop_item54.py` | 17 | 0 |
| `tests/test_watcher_trigger_approval.py` | 74 | 1 |

There are no new test files. These two test files gained cases:
`/home/michael/.local/state/api-agents/worktrees/20261227-175314-s928a/tests/test_watcher_trigger_approval.py`
(`test_cap_sends_one_text`, `test_cap_text_that_raises_changes_nothing`, `test_cap_text_never_at_person`, and a
stand-in in `rig`) and
`/home/michael/.local/state/api-agents/worktrees/20261227-175314-s928a/tests/test_practice_loop_item54.py`
(`test_the_cap_sends_one_practice_text`). Gate 22 is not affected.

`package_s928a.diff` is on 9691f25: `git apply --check` passed in a fresh `git archive HEAD` tree.

## What was run (one file at a time, 4 GB, no swap, foreground, `PYTHONPATH=<guard>:.:tests`)

Every command started with `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY CUDA_VISIBLE_DEVICES=`.
The practice files used a private index from my own worktree's git dir, as in `gitenv15.sh`, with my own folders.

| Run | Tree | Result | Log |
|---|---|---|---|
| new cap cases, approval file | base + new test file | **3 failed** (red before) | `base_tta_k.log` |
| new cap cases, approval file | new | 3 passed | `new_tta_k.log` |
| item54 cap cases (`three_refused...` + new) | base + new test file | new case **failed**, old passed | `base_t54_cap.log` |
| item54 cap cases | new | 2 passed | `new_t54_cap.log` |
| `test_watcher_trigger_approval.py` whole | new | 251 passed | `new_tta.log` |
| `test_practice_loop_item54.py` whole (names `_trigger_approval`), 5 chunks | new | 17+16+16+15+11 = 75 passed | `new_t54_00..04.log` |
| `test_watcher_safety_repairs.py` (pytest collects nothing, so script form) | new | 21/21 PASS, sentinel PASS | `new_test_watcher_safety_repairs_script.log` |
| `test_retrain_histories.py` | new | 257 passed | `new_test_retrain_histories.log` |
| `test_why_report_flags.py` | new | 32 passed | `new_test_why_report_flags.log` |

No red in new, so there was nothing to compare against base.

Path grep before running: every hit (`daily3_current.json`, `sealed_pools.jsonl`, `p.json`, `fixture-seals.jsonl`,
`/usr/local/bin/cluster_notify.sh` in `TgRecorder`'s assert) is a made-up file under `tmp_path`, a relative name in
a fixture folder, or a name compared and never opened. No hit led into `/home/michael/distributed_prng_analysis`.

Planted faults (each caught, then reverted; files byte-checked against the worktree):
1. Send all saved `CAP_REACHED` notices, not only this look's (`[start:]` removed): `test_cap_sends_one_text` and
   `test_cap_text_that_raises_changes_nothing` failed (`fault1.log`).
2. Sender error not caught (`except Exception` changed to `except ZeroDivisionError`):
   `test_cap_text_that_raises_changes_nothing` failed (`fault2.log`).
3. Practice not said (`if practice is not None` changed to `if False`): `test_the_cap_sends_one_practice_text`
   failed (`fault3.log`).

Not run: everything on the forbidden list. `test_watcher_dispatch_nollm_notify.py`,
`test_practice_random_control.py`, `test_loop_attribution.py` and `test_practice_loop_aligned_s911a.py` were not run:
they name no function I changed, and for them I only read where their sender comes from (table above). No Beta or
Gemini review, no attack agent: neither was asked for in this brief.

## Done

Points 1 to 6: done. Tests: done (red before, green after, three planted faults). Diff, READY, logs, SHA256SUMS: done.
Test trees removed: done.
