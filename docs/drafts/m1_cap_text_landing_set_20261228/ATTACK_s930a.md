BREAK 0, GAP 1, NIT 6. The package can go on. GAP 1 is a wording fix in the practice branch of the text, with a tried diff in `proposed_s930a.diff`.

# ATTACK s930a on package s928a (one Telegram text at CAP_REACHED)

Base: 9691f25ce190afaf4a60a8361cef4758ec5ded0d (first command printed `9691f25`).
Inputs: `sha256sum -c --quiet SHA256SUMS_lead` in `~/s930a_inputs` printed nothing, rc 0, so all match.
Proof and scratch folder: `/tmp/s930a_work` (base, new, two fault trees and one proposal tree, all `git archive HEAD`; private git index and objects; guard; probes). It was removed at the end, see the last section. Log tails are kept in `logs/` here.
Nothing here measures hit rate. No seed is looked for.

## Prior record

Searches run, with their scope:
- `grep -rlnE "CAP_REACHED|cap_notified|s928a|RETRAIN CAP"` over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`, `docs/TB_RULING_REQUEST_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/`. Hits:
  - `docs/exchange/from_gemini/X-M1-ITEM25_R1_GEMINI_REVIEW.md:44,115,125` covers the cap's streak and its tests.
  - `X-M1-ITEM59_R2_GEMINI_REVIEW.md:52,55,197` covers closing kept approvals, `CAP_REACHED` among them.
  - `docs/exchange/from_beta/X-FETCH-TRANSPORT_R1_BETA_REVIEW.md` is a different cap: the scraper's `RUN_CAP_REACHED`.
  - None of them is about a text at the limit.
- `grep -n "^| B129" docs/TODO_CONSOLIDATED.md`: row B129 at line 530 (WATCHER autonomy; asks a person once at the limit).
- `grep -rn loop_regime_search docs/TODO_CONSOLIDATED.md`: row B236 at line 635 (the regime day, M1 item 27).
- `grep -rlnE "practice.*step1-search-open|step1-search-open.*practice" docs/`: nothing outside this folder.
- Code read: `agents/watcher_trigger_approval.py` (`claim`, `_state`, `_publish`, `_cap_notice`, `_track`, `_charge`, `_reconcile`, `_launch`, `_decide`, `process`); `agents/watcher_dispatch.py` (`_trigger_approval`); `agents/watcher_agent.py` (`notify_telegram`, `_tg_finish`, `step1_search_cli`, the main entry, `run_daemon`); `agents/watcher_loop.py` (`_watcher_retrain`, the regime search, `configure_practice_watcher`); `agents/retrain_check.py` (`recover`).

Items:
- The text at the limit: ALREADY RECORDED as the gap of the order (B129; brief s928a).
- GAP 1 (practice text names `--step1-search-open`): NEW.
- NIT 1 to NIT 6: NEW as findings on this package. NIT 6 describes existing notice behaviour that predates the package.
- Changes a ruling: none.

Not searched: the host, the ser8 archives, the private repository, project files outside the repository, and `logs/e2e_session/OWNER_RULING_*.txt`.

## How the runs were guarded (no test sent a real text)

- Every test and probe ran with `PATH=/tmp/s930a_work/guard/bin:$PATH`. The `cluster_notify.sh` there only writes a line.
- `PYTHONPATH` started with the guard folder, whose `sitecustomize.py` sets an audit hook. The hook logs and refuses:
  - any `subprocess.Popen`, exec or spawn that names `cluster_notify` outside the guard folder;
  - any `open` of `/usr/local/bin/cluster_notify*`.
- A probe Popen of `/usr/local/bin/cluster_notify.sh` was refused and logged, so the hook was live.
- My first version of the hook also refused an `open` of the tree's own `cluster_notify.sh` copy. Two item54 cases went red because of that. That was the guard, not the package, and those reds were discarded. I narrowed the hook as above and reran them.
- After that, at the end of every run, `hook.log` was absent and the PATH stand-in's log was absent. Every text went to Python stand-ins.

Every command ran in the foreground, one test process at a time. Each started with `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY CUDA_VISIBLE_DEVICES=` and ran under `systemd-run --user --scope -p MemoryMax=3G -p MemorySwapMax=0`. Nothing was killed for memory.

Path grep before running: `tests/test_watcher_trigger_approval.py`, `tests/test_practice_loop_item54.py`, `tests/test_loop_attribution.py`, `tests/test_practice_random_control.py`, `tests/test_practice_loop_aligned_s911a.py` and `tests/test_attack_s467a_b143_b144.py` were checked for `/home`, `expanduser`, `~`, `distributed_prng_analysis` and dataset, pointer, ledger and seal names.
- No hit pointed into `/home/michael/distributed_prng_analysis`.
- The dataset, pointer, ledger and seal names found are made-up files under `tmp_path` or relative fixture names (for example `daily3_current.json` written as "stand-in pointer", `fixture-seals.jsonl`).
- item54 sets `watcher_agent.REPO_ROOT` to its temporary `out`.
- So these files ran.

## Findings

### GAP 1: in a practice run, the text names a command the practice loop does not use
- **File and line:** `agents/watcher_dispatch.py`, `cap_text`, new line 976: `"\nA person opens a new search with watcher_agent.py --step1-search-open"`. It is sent the same way whether `practice` is set or not.
- **Inputs:** a practice workspace with `trigger_approver.retrain = watcher`. Three retrains in a row without a counted hit, through the practice loop (`agents/watcher_loop.py:3586`, `practice=` set). READY says this is where the text first works.
- **What happens:**
  - The text tells the owner to open a new search with `watcher_agent.py --step1-search-open`.
  - The practice loop never reads the Step 1 search ledger: `grep -n "step1_search\|open_search\|search_id\|loopback" agents/watcher_loop.py` finds nothing.
  - A new window in practice is the loop's own regime search (`REGIME_POLICY = "loop_regime_search"`, `agents/watcher_loop.py:73`). It runs as a `decision.json` with `regime_search` and `FULL_REPLAY_STEPS`, which a person approves with `--approve-loop` (`_regime_action_hint`, about lines 3295-3311).
  - `step1_search_cli` (`agents/watcher_agent.py:915-1000`) has no practice check, and it runs in `main` before the practice-workspace guard. That guard covers only `--approve-loop` and `--reject-loop` (`agents/watcher_agent.py:6386-6403`).
  - So in a practice workspace the command is not refused. It writes a search record into `prng_analysis.db` in the current folder. It freezes the dataset alias of whatever program it was started from (`p05_freeze_dataset`, `REPO_ROOT/daily3_current.json`). Started with the main checkout's program, that is the real pointer.
  - Either way the practice loop ignores what it writes.
  - This is the one place in the text that is not true for practice. Following it does not give the practice run a new window.
- **How shown:** by reading only. I did not run `--step1-search-open`, because it would resolve a dataset pointer.
- **Smallest correction:** in the practice branch only, name the practice route. The real-run line stays, and gains `...` (see NIT 5).
  - Tried diff: `proposed_s930a.diff`. It changes 1 line into 4 in `cap_text` and 1 assert in the item54 case.
  - With it, `test_watcher_trigger_approval.py` gives 251 passed and the item54 cap cases give 2 passed (`logs/prop_tta.log`, `logs/prop_t54_cap.log`).
  - The proposed wording says that the regime search "a person approves with --approve-loop". The lead or the owner should confirm it: whether a regime search needs a person depends on the `loop_regime_search` settings of the workspace.

### NIT 1: a sender that raises Ctrl-C (a `BaseException`) replaces the look's own result or exception
- **File and line:** `agents/watcher_trigger_approval.py`, `_cap_texts`, `except Exception` in the `finally`.
- **What happens:** probe `logs/probe_q2.py`, made-up store, run on base and on new.
  - For every exception planted in the look (`ValueError`, `KeyError`, a custom exception, `KeyboardInterrupt`, `SystemExit`), new returns or raises exactly what base does. That holds both for a scan (returns `0` or `APPROVAL_UNAVAILABLE`) and for a direct request (`APPROVAL_UNAVAILABLE`, `REQUEST_UNAVAILABLE`).
  - A sender that raises `RuntimeError` is swallowed and logged as `CAP_REACHED text not sent`.
  - A sender that raises `KeyboardInterrupt` turns a normal return (`0`, `REQUEST_UNAVAILABLE`, `APPROVAL_UNAVAILABLE`) into a raised `KeyboardInterrupt`. It also replaces a planted `SystemExit` or custom exception (`logs/probe_q2_new.log`).
  - The real `notify_telegram` catches `Exception` itself. So this happens only if the operator presses Ctrl-C during the send, and then it is the same as a Ctrl-C a moment later.
- **Correction:** none proposed. Swallowing Ctrl-C would be worse.

### NIT 2: the sender runs while the approver's claim is held
- **File and line:** `process`, `with claim(root) as directory, _cap_texts(directory, notify):`. `_cap_texts` exits before `claim` does.
- **What happens:** a slow sender (probe: `sleep(2)`) delays the return of the look by its own time, and the claim is held all that time. A second caller gets `CLAIM_BUSY`, or `0` for a scan. The real `notify_telegram` is a non-blocking `Popen`, so this lasts milliseconds. The other WATCHER texts call the same sender in the same synchronous way, but not under this claim.
- READY states this as a limit. The other side of it is good: a second caller cannot send a second text while the first is sending.
- **Correction:** none needed.

### NIT 3: at `person`, with a kept decision or an unfinished swap, the state is read twice more
- **File and line:** `_trigger_approval` always passes `recover`, so `process` enters the claim at `person` whenever `has_kept` or `retrain_check.unfinished` is true. `_cap_texts` then reads `state.json` on entry and again on exit.
- **What happens:** probe `logs/probe_q3.py`, policy `person`, `recover` given:
  - base reads `_state` 3 times, new reads it 5 times;
  - the result is the same (`0`), no text is sent, and no file is written;
  - the only file change in both trees is the same new `claim.lock`.
- So the answer to Q3 is yes: the files, words and exit codes are the same, but there are two more reads of the state.
- **Correction (only if wanted):** pass `notify` only when the policy just read selects `watcher`. One condition, not tried.

### NIT 4: READY's table of tests that can reach the approver leaves out four files
- **Files:**
  - `tests/test_attack_s467a_b143_b144.py`: `notify_telegram` is replaced at lines 34 and 62, and `_scan_watcher_requests` at line 73. I ran it: 26 passed, guard clean.
  - `tests/test_watcher_b109_loopback.py`: `notify_telegram` is replaced at line 88, and `_scan_watcher_requests` is set to `lambda: 0` at line 2074. Not run.
  - `tests/test_watcher_safety_repairs.py`: `notify_telegram=lambda` at line 263, its own `_scan_watcher_requests` at line 359, and a `Popen` that raises at line 487. Not run.
  - `tests/test_watcher_halt_persistence.py`: `notify_telegram` is replaced at lines 176, 219 and 384. It is on the forbidden list, not run.
- Each one has a stand-in sender, or does not reach the approver at all.
- I found no stand-in that is taken away before the look ends:
  - `played` (`tests/test_practice_loop_item54.py:1653`) sets the stand-in for the whole `with`;
  - the new item54 case sets its list inside that `with`;
  - the `rig` stand-in lasts for the whole test;
  - `cap_text` looks up `watcher_agent.notify_telegram` when it is called.
- `_trigger_approval` reads the policy from `_project_root()`. The shipped file is at `person`, so a test that does not move `_project_root` cannot reach the limit.
- **Correction:** add the four rows to the table. Not a code change.

### NIT 5: the real-run line names the command bare
- **Line:** `cap_text`: `watcher_agent.py --step1-search-open`. Run bare, it exits 2 with `ERROR: --step1-search-open needs --search-range-start and --search-range-end` (`agents/watcher_agent.py:953-958`).
- The text at `agents/watcher_agent.py:3430` writes `--step1-search-open ...`, and the one at 4916 writes it bare. The brief asked for "exactly as another text names it", so the package meets the order.
- **Correction:** add ` ...`, as at line 3430. It is folded into `proposed_s930a.diff`, and the test still finds `watcher_agent.py --step1-search-open`.

### NIT 6 (behaviour from before the package): "until a counted hit" is not the only thing that brings approving back
- **Lines:** `_decide` blocks only while `limits["streak"] >= cap`, and `cap` comes from `watcher_policies.json` `trigger_approval_limits.max_streak` (`_limits`). `cap_notified` is reset only in `_track` after a new counted hit (lines 568-571).
- **What happens:**
  - Raising `max_streak` in the policy also brings approving back. (A policy change also closes any kept rows with `POLICY_CHANGED`.)
  - If the streak then reaches the new limit without a hit, `cap_notified` is still `True`. There is then no second notice, and so no second text.
  - The text follows the notice, as the order asks ("one again, as the notice does it").
- What brings the count down (`_refresh_streak`): only a counted hit with a later ordinal than the last one. A new search does not lower it. The text says this correctly ("approves no more retrains until a counted hit"), and it does not claim that the search command restores approving.
- **Correction:** none in this package. Recorded for the owner.

## What I tried and found right

1. **One text per limit**
   - The claim is `flock(LOCK_EX | LOCK_NB)` and is taken before `_cap_texts` is built. So two starts at once give one look and one `CLAIM_BUSY`, and never two reads of `start`.
   - A scan and a direct request in the same minute: the second look starts with `start = len(notices)`, which already counts the saved `CAP_REACHED`. The package test `test_cap_sends_one_text` (scan, refused request, restart) is green.
   - Nothing in `agents/` cuts, thins or rewrites `state["notices"]`. It is only ever appended to (`_notice`; `grep -n notices` over the approver, `retrain_check`, `retrain_swap` and `watcher_loop`).
   - Nothing writes `state.json` outside the claim. `_save` and `_publish` are called only inside `process`. `retrain_check.recover` changes the in-memory state that `_recover_swaps` then publishes.
   - So the place where new notices begin cannot move inside a look.
   - A store that is damaged or missing at the start gives `start = None`: no text, and the look fails as on base. A store damaged at the end is logged as "text not sent", with nothing more.
   - Kills:
     - before the save: no notice is saved and `cap_notified` stays false. The next look writes `CAP_REACHED` again (`_track` and `_charge` both call `_cap_notice`) and sends one text then.
     - after the save and before the send: the text is lost and the notice and its log line stay. This is the stated limit.
   - Planted fault F1 (`start` one too early, so an older notice is sent): `test_cap_sends_one_text` and `test_cap_text_that_raises_changes_nothing` go red (`logs/f1_tta.log`, `logs/fault1.diff`).
2. **The text changes nothing**
   - Every return value and exception of the look is the same as on base (probe above).
   - Planted fault F2 (the `_cap_texts` body swallows the look's own errors): 4 existing tests go red, among them `test_outer_recursion_error_releases_claim` and `test_durable_write_failure_and_failed_launch` (`logs/f2_tta.log`, `logs/fault2.diff`).
   - A sender that hangs holds the look and the claim for as long as it hangs (NIT 2). The real sender cannot hang, because it does not wait for the script.
   - In the practice loop, `_trigger_approval` sits inside `except Exception` (`agents/watcher_loop.py:3577-3594`).
3. **At `person`:** same result, no text and no file written. There are two more reads (NIT 3).
4. **The words**
   - "Predicting and grading go on" is true in the practice loop: a refused retrain leaves the cycle on the old model, and Step 6 runs (`_watcher_retrain` docstring, line 3567; in the item54 case the loop goes on to its later cycles after the limit, with two `CAP_REACHED` cycles).
   - In practice, `--step1-search-open` is wrong (GAP 1).
   - What brings approving back is a counted hit, or a raised `max_streak` (NIT 6).
   - The streak counts every charged retrain, live or refused (`_launch`: `if ok or ...: _charge`), and two rollbacks of one model count as one. So "N retrains in a row without a hit" is accurate.
   - The run name comes from `watcher_run_name()`, the same as `_tg_finish`. There is no draw id or file name in the text.
5. **Runs in the new tree:**
   - `test_watcher_trigger_approval.py` whole: 251 passed.
   - item54 `-k cap`: 2 passed.
   - `test_loop_attribution.py`: 1 passed.
   - `test_practice_random_control.py`: 34 passed.
   - `test_attack_s467a_b143_b144.py`: 26 passed.
   - `test_practice_loop_aligned_s911a.py`: 5 failed, 1 passed, 9 errors. The base tree gives the same list of reds, by name (`diff` of the FAILED/ERROR lines is empty; `logs/base_...s911a.log`, `logs/new_...s911a.log`). The reds come from `practice learn exited with status 1` in the module fixture `played`, on base as well. So it is not this package. I did not trace its cause; it may be my environment.

## What I did not try

- I did not run `--step1-search-open` at all: it would resolve a dataset pointer.
- I did not run the daemon road (`run_daemon` and `_scan_watcher_requests` in a live process). I did not establish whether predicting goes on for the real daemon outside the practice loop. That reading would be wider than this attack. The practice loop is shown above.
- Not run: `test_watcher_b109_loopback.py` and `test_watcher_safety_repairs.py` (only read for their stand-ins), the item54 file whole, and everything on the forbidden list.
- No real kill signal was sent to a look. The kill cases were judged by reading the order of the save and the send.

## Logs (tails, in `logs/`)

| What | Log |
|---|---|
| approval tests, new | `new_tta.log` |
| item54 cap cases, new | `new_t54_cap.log` |
| four approver-reaching files, new | `new_test_loop_attribution.log`, `new_test_practice_random_control.log`, `new_test_practice_loop_aligned_s911a.log`, `new_test_attack_s467a_b143_b144.log` |
| s911a, base (same reds) | `base_test_practice_loop_aligned_s911a.log` |
| probe Q2 (exceptions), base and new | `probe_q2.py`, `probe_q2_base.log`, `probe_q2_new.log` |
| probe Q3 (person reads), base and new | `probe_q3.py`, `probe_q3_base.log`, `probe_q3_new.log` |
| planted faults | `fault1.diff`, `f1_tta.log`, `fault2.diff`, `f2_tta.log` |
| proposed correction | `../proposed_s930a.diff`, `prop_tta.log`, `prop_t54_cap.log` |
| guard | `sitecustomize.py`, `guard_cluster_notify.sh` |

## Cleanup

`/tmp/s930a_work` was removed by its full name at the end. Pytest's own `/tmp/pytest-of-michael/` folders were left alone, because other sessions may share them.
