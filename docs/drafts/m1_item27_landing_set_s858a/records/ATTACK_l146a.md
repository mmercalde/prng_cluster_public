## Prior record

**Searches run** (this worktree, `7fae29648eab5f11c42344920dd681589cc55c6a`): `grep -rl -i -F -- "<word>" S | sort -u`, S = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange docs/drafts` (`TB_RULING_*` covers the requests), for `item 27`, `limit 40`, `sealed by hand`, `grade_call.json`, `c13_request_audit_only.json`.
**Found:** Beta's request and review of item 27 (`docs/exchange/to_beta/`, `from_beta/X-M1-ITEM27_R1_*`, read nearly whole, the longest lines cut) and `docs/exchange/LEDGER.md:194`. The two file names also stand in the item 6 and 7 plans in `docs/drafts/`; I listed those and did not read them.

| Item | Label |
|---|---|
| G1 limit 40 leaves out two cases | the undisturbed day and the kill before `pre_seal.json` ALREADY RECORDED (READY limit 40); the kill after it, and a line of the same version with another k, NEW |
| G2 the stop does not say what to do | NEW |
| G3 more files where one read error stops for good | `context.json`, `pending.json` ALREADY RECORDED (limit 39); the audit, `grade_call.json`, the two histories and the receipts NEW |
| G4 lines no test holds | NEW |
| G5 a kill inside the seal's write stops for good | the class ALREADY RECORDED (`seal_class`'s own text, `agents/watcher_loop.py:918-928`); missing in the READY: NEW |
| What forbids turning it on | ALREADY RECORDED (READY limit 1) |

CHANGES A RULING: nothing. **Not searched:** the hosts, SER8 archives, the private repository, the `logs/` ruling files, files outside the repository.

# l146a: the last read of item 27 (delta attack on s819a)

**BREAK 0, GAP 5, NIT 5.** Both of Beta's LIVE points are closed by run. No read error, damaged file or kill gave a second line for a draw. One case still does, as on main: a person sealed the open draw by hand before the cycle.

Inputs: `sha256sum -c` rc 0. The package applies on `7fae296` with no moved hunk and gives the five sha256 of the READY. No process was killed for memory; the highest use was 560 MB.

## Findings

| # | Class | What | Shown by |
|---|---|---|---|
| G1 | GAP | **Limit 40 is not whole.** (a) If the hand line stood before the cycle and the kill came after `pre_seal.json` was written, the next start seals the draw again and ends `COMPLETE`: two lines. The READY names only the undisturbed day and the kill before `pre_seal.json`. (b) A hand line of the **same** version with another k now stops for good (`partial_seal`); the READY speaks only of another version. Main writes the second line in all these cases. `watcher_loop.py:948-967` | `a4_new`, `a4_main` |
| G2 | GAP | **The stop does not always say what to do.** With `decision.json` there (killed before `pre_seal.json`), the loop prints only `[LOOP] cyc_... STOPPED readback_mismatch`, and the next start `LATEST_CYCLE_STOPPED ...; operator decides`. The helpful text comes only when `decision.json` is not there. `:1689-1701` against `:1729-1735` | `a4_new`, "what the loop says" |
| G3 | GAP | **Limit 39 is too short.** With the switch on, one read error of `c13_request_audit_only.json` (15 of 25 reads), `grade_call.json` (5 of 5), `train_history.json` (5 of 5) or `holdout_history.json` (5 of 5) also stops the loop for good. That is so on a waiting day, a day cut off before its request, and a rejected day not yet sealed. `:1185-1186`, `:1316`, `:1333`, `:2183-2190`. With either switch, an error on the receipts file inside the seal's own write leaves a line without a receipt, and then `partial_seal` (9 of 45); the package does not touch that code (`pool_contract.py:482`) | `a1_on_reg`, `a1_on_rej`, `a1_off_*` |
| G4 | GAP | **Four changed lines are held by no gate of Lane A** (L01, L03, L14, L18 below). L01 is the line that stops a second line for another k | `a6_*` |
| G5 | GAP | A kill between the ledger line and its receipt, or in the middle of the line, stops the workspace for good. Nothing is sealed twice; the code means it so. The READY's limits do not say it | `a3_*` |
| N1 | NIT | With a hand seal of the same version and no `decision.json`, the loop says "this cycle's finished seal"; it was the person's. `:1728` | `a4_new` |
| N2 | NIT | "The next start goes on" needs a next start: the refusal ends the running loop. Nothing in the package starts it again | `a1_*` |
| N3 | NIT | The text of planted faults MA67, MA75, MA76 and MA77 stands in four places; they hit the right one only because it is the first | `ftc` |
| N4 | NIT | The READY's base is `7569cf9`; the landing needs `7fae296` in it. The bytes are the same | apply run |
| N5 | NIT | The order "First" before "Then" in the refusal can be spoilt without a red test (L24) | `a6_d` |

## 1. The builder's probes again, on this package

| Finding | State | Run |
|---|---|---|
| Limit 35, `c13_result.json` | fixed with the switch on; off: 2 of 17 stop for good, as stated | `p3_new` |
| Limit 36, `pre_seal.json` read error, missing, malformed | fixed: two lines 0 of 17 and 0 (main 2 and 4) | `p3_new`, `p3_main` |
| Limit 37, later reads of `decision.json` | fixed: 0 of 27 stop (main 10 of 20) | `p3_new`, `p3_main` |
| `context.json` | not fixed, stated: 13 of 23 | `p3_new` |
| `pending.json` | not fixed, stated: 1 of 1 | `p3_new` |
| Both records lost, 52 cases | Step 6 again 14, two lines 0 (main 34 and 20) | `y1_new`, `y1_main` |
| Ordinary restart without a seal | goes on | `p1_new` |
| Same draw published again | stops before Step 6 (`version_gap`), main too | `p4_*` |
| Line from before the cycle | changed: stops after a kill before `pre_seal.json`; two lines on an undisturbed day | `p5_*` |
| His 30 planted faults | 30 of 30 caught again | `a8_a`, `a8_b` |

My `p3` lines equal the builder's log on both trees. Not run again: his red runs on s812a's code, because that needs a third tree. READY limits 35 to 37 are true as worded.

## 2. Beta's two points

**Every read, not only the named ones** (`a1_*`): one error at every read of every workspace file the loop process reads, then two clean starts. Day kinds: the first day, the second, the day after an abstention, the day after a stale request, waiting and rejected days. Not covered: reads inside the Chapter 13 child, and the copied manifests and models.

| | Reads failed | Stops for good | Two lines for a draw |
|---|---|---|---|
| `decision.json` | 38 | 0 | 0 |
| `pre_seal.json` | 24 | 0 | 0 |
| all files together | 632 | see G3, G5 and point 5 | **0** |

**Damaged files** (`a2_*`): `decision.json`, `pre_seal.json` or both; missing, empty, cut, from another cycle, from another workspace, `{}` and `[]`; first and second day; sealed, not sealed, sealed from another version. 117 cases:

| | Two lines | Two receipts |
|---|---|---|
| This package | **0** | **0** |
| Main | 34 | 34 |

Without read right, or with an error of the look instead of the read: 24 cases, no second line, every next start goes on (`a7_new`). Left as stated: `[]` as `decision.json` crashes at each start (limit 20); both files empty or cut refuse each start, also when nothing was sealed (limit 29).

Beta's Q6: the words are corrected and stand in the order Beta asked for (G53 green).

## 3. A real kill

`SIGKILL` of a separate process, then two starts, then the next day (`a3_*`): 19 places from the grade to the release, on the first and second day, with the switch off and on; 4 places on the regime day; 3 in the rejection; 11 on the rejected day.

- **No second line and no second receipt in any case.**
- Everywhere but inside the seal's write, the draw ends sealed once and the next day runs. On a regime day the request waits.
- Killed in the middle of the ledger line, or between line and receipt: stops for good (G5).

## 4. A hand seal and a kill (limit 40)

| Hand line, there before the cycle | Not killed | Killed before `decision.json` | before `pre_seal.json` | after it, before the seal |
|---|---|---|---|---|
| another version | **two lines** | stops | stops | **two lines** |
| same version, another k | **two lines** | stops | stops | **two lines** |
| same version, same k | **two lines**, then stops | stops | completes with the hand line | completes with the hand line |

A hand line that comes **after** the kill never leads to a second line. Of the 21 cases run, main ends with two lines in 15, this package in 5.

**Is the sentence true and enough?** The long text is true (but N1) and enough: stopped for good, delete nothing, show `cycle.json`, new workspace. It is printed only when `decision.json` is not there. Killed before `pre_seal.json`, the person gets one line and no advice (G2).

## 5. `context.json`

**True:** one read error stops the loop for good: 13 of 23 in the builder's probe, 20 of 31 in mine. It is never sealed twice, also not on the first day or after a stale request.
**Four lines?** By reading: three for `context.json` (`:1562`, `:2551`, `:2630`), one or two more for `pending.json`. I built none.
**Can leaving it out hurt M1?** Yes, but no more than main does today: an undisturbed day never reads the file back. The error must come on a start after a broken-off cycle; then the workspace is lost and a person must make a new one.

## 6 and 9. Off is off

**Yes** for valid days and ordinary restarts, by run on both trees:

- The builder's 42 scenarios in three parts: equal byte for byte after his replacements (`logs/off_compare_sha256.txt`).
- The shipped `watcher_policies.json` of each tree, no new option, 22 calls of the loop, approve and reject paths (wrong id, wrong cycle, stale, stop switch, twice, edited decision): exit codes, messages and files equal (`a5_*`).

These calls enter at `LoopRunner`, not at the command line of `watcher_agent.py`, which the package does not change.
**Not equal, on purpose,** also with the switch off: broken-off days with a damaged or unreadable record, or with a hand line. There main seals twice or stops, and the package refuses or stops.

## 7. What forbids turning it on

**On the first regime day the loop waits for a person, and even an approval in time answers `REGIME_DISPATCH_UNAVAILABLE`, so no later draw is sealed.** Run: `a7_new`, part B. Three more draws came out: with the switch off 3 more lines, with it on none.

## 8 and 11. My planted faults

24 faults, each put in once. 16 caught, 8 not. Caught means by a Lane A gate; the other suites were not run against them.

| Fault | Result |
|---|---|
| L01 without `pre_seal.json`, a line of another k is not looked for | **not caught** |
| L02 ... every line of every draw counts | G54 |
| L03 `c13_result.json` without read right counts as lost | **not caught** |
| L04 a malformed record is refused, not taken as lost | G51 |
| L05 the read right after the decision was made | G57 |
| L06 the binding check hides a `c13_result.json` error | G55 |
| L07 approve ignores the stop switch | G53 |
| L08 approve ignores the policy file | G48 |
| L09 `pending.json` origin and request id not checked | G49 |
| L10 `pending.json` schema not checked | G49 |
| L11 the full list is no longer held back | G49 |
| L12 an uncounted grade may open a rerun | not caught; `check_grade` already asks for it (`:1172-1174`) |
| L13 audit process number not checked | G49 |
| L14 two durable grades accepted | **not caught** |
| L15 `[true, 2, ...]` accepted as the step list | not caught; the full list cannot be started anyway |
| L16 conflict note not recorded | G49 |
| L17 the stale route loses the decision | not caught; no effect, that state does not use it |
| L18 an approved cycle completes without its decision hash | **not caught** |
| L19 a receipts file that shrank is not noticed | G50 |
| L20 the saved hold is not taken over | G48 |
| L21 `cycle.json` loses the regime notes | G48 |
| L22 a saved decision is not checked at the restart | G49 |
| L23 `pending.json` loses the link to the rejected request | G48 |
| L24 the refusal says "Start again" first | not caught (N5) |

In this round's lines: L01 to L06, L17, L18 and L24.

## 10. The withdrawn test

None. `counted test`, `commitment`, `independent schedule` and `governing commitment` stand nowhere in the package or the READY.

## 12. The READY's sentences

True by run or by count: 496/44 lines, 32/22 since s812a, the line numbers I looked up, the tables of the probes, 30 of 30, limits 35 to 37 and 41, "off".
Not whole: limit 39 (G3) and limit 40 (G1). Missing: G5.

What is left, on this base:

- `agents/watcher_loop.py:1562`, `:2551`, `:2630`: `context.json`, one error stops for good or crashes.
- `:1570`: `pending.json`, the same on a waiting day.
- `:1185`, `:1316`, `:1333`, `:2186`: audit, `grade_call.json` and histories, the same with the switch on.
- `:2204-2217`: with the switch off, `c13_result.json` while the decision is made, as on main.
- `:961`: a hand line from before the cycle is not seen when `pre_seal.json` was written after it.
- `:1699-1700`: the stop with one line and no advice.
- `:2271-2272` (`run_steps`) and `:2683` (approve): the full rerun cannot be started.

## 13. The smallest part that does the job

The requirement: M1 runs unattended, and a broken-off cycle goes on without a second line.

| Hunk in `watcher_loop.py` | Needed | Why |
|---|---|---|
| `_read_or_refuse`, `_record_refused`, and their use in `reconcile`, `_reconcile_seal`, `_reconcile_approval`, `_advance`, `write_pending` | yes | Beta's LIVE point; main stops for good or seals twice |
| `seal_class`, `:961` | yes | the second line without `pre_seal.json` |
| `_seal_without_decision` | yes | main seals twice when `decision.json` is lost |
| `_audit_ref` | yes | otherwise a crash instead of a named refusal |
| `_c13_or_refuse`, `read_owned_json(strict)`, the three re-raises | only with the switch on | with it off nothing calls them on this path |
| `decide`, `validate_steps`, `regime_*`, `_replay_decision`, `_prior_rejected_regime`, the conflict note | no for this requirement, yes for item 27's own content | they record a regime day; with the switch off they change nothing |
| `_regime_action_hint`, the reject text | only with the switch on | Beta's LIVE point Q6 |
| the hold in `run_steps` | yes, as long as the regime part is there | nothing else keeps the full list from running |
| `watcher_policies.json` | no | a missing block means off (run "without the block") |
| the three test files | yes | they hold the lines above |

## Suites on this base

| Suite | Result |
|---|---|
| Lane A, in parts | 40 of 40 (G21 needs git; run with this worktree's git folder, read only) |
| `test_b140_loop_staged_name.py` | 38 passed |
| `test_walk_forward_gate_loop_hook.py` | 17 passed. A first run had 10 red: my scratch folder lay in `/dev/shm`, which the gate refuses |
| `test_dataset_histories.py` / `test_watcher_halt_persistence.py` / `test_watcher_trigger_approval.py` | 60 / 59 / 88 passed |
| `test_watcher_b109_round_a.py` / `test_watcher_b109_loopback.py` | 139 / 219 passed |
| `test_walk_forward_gate_apply.py` | 77 passed, 1 skipped |
| `test_b179_no_final_before_target.py` / `test_watcher_dispatch_nollm_notify.py` / `test_watcher_retries_zero_r18.py` | 13 / 35 / 32 passed |
| `test_why_report_flags.py` | 27 passed, 1 failed, 4 errors; the same on main in this tree without git |
| `test_b183_ledger_header.py` | 16 passed, 2 failed; the same two on main |

**Not run:** `tests/test_loop_entry_replay.py` (VM101 only; it has never run with the package). From the READY's list also `test_walk_forward_gate_blind.py`, `test_proof_select.py`, `test_attack_s519a.py`, `attack2_item7/test_io_apply.py`, `test_b136_step5_all_families_failed.py` and `test_step3_history_guard.py`.

**Fixed paths:** none of the files I ran names `/home/michael/distributed_prng_analysis`. Lane A puts every pointer, ledger and seal file under `WL_SELFTEST_DIR` (`:51`, `make_ws`); `test_b140` under a `TemporaryDirectory` (`:69`); the gate hook under `U3_TEST_TMP` (`:30-31`); `test_b179` under `mkdtemp` (`:44`); the others under the test's own temporary folder. `/tmp/cluster_progress.json` in Lane A is a default value that G21 compares; the write there is faked (`:1433-1461`).

## Conditions

One test process at a time, in the foreground, two threads. The kill probe's own child is the process that is killed. No training, no pipeline step, no network, no commit. All draws are made up; nothing here measures hit rate. Two trees, `/var/tmp/l146a.i594k9`, and a work folder, `/dev/shm/l146a.UvdsqY`; both are removed. `probes/run_disk.sh` is `run.sh` with the work folder on disk.
