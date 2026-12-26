## Prior record

**Searches run** (s819a, worktree at `7569cf9`). Each `grep -rl -i -F -- "<word>" S | sort -u`, S = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange docs/drafts` (`TB_RULING_*` covers the requests), for: `item 27`, `ITEM27`, `s812a`, `s815a`, `CYCLE_RECORD_UNREADABLE`, `read error`, `sealed twice`, `pre_seal.json`, `c13_result.json`. Also `grep -nE '^\| B... '` in `docs/TODO_CONSOLIDATED.md`.

**Found:** item 27 in Beta's request and review (`docs/exchange/to_beta/` and `from_beta/X-M1-ITEM27_R1_*`) and `docs/exchange/LEDGER.md`. Other hits on the file names are the plans and packages of items 6, 7 and 17 in `docs/drafts/`. I listed those files by name and did not read them through. s812a's and s815a's papers are not in git; I read them from this job's inputs.

| Item | Label |
|---|---|
| Beta's findings 2, 3, 4 and Q1; limits 1 to 34 | ALREADY RECORDED (Beta's review; `READY_i27_s812a.md`) |
| Limits 35, 36, 37 | ALREADY RECORDED (`READY_i27_s812a.md`); closed here |
| Limit 39: one read error on `pending.json` or `context.json` stops the loop for good | `context.json` ALREADY RECORDED (this job's brief); `pending.json` NEW |
| Limit 40: a line for the open draw that stood in the ledger before the cycle began | NEW |
| Limit 41: with the switch off, one read error on `c13_result.json` stops the loop for good, as on main | NEW |

CHANGES A RULING: nothing. **Not searched:** the hosts, SER8 archives, the private repository, the `logs/` ruling files, project files outside the repository. The owner's words of 12:14 PM and 4:17 PM are quoted from the brief.

# READY: M1 item 27, the second half of the answer to Beta R1 (s819a)

**Built: yes.** Limits 35, 36 and 37 are closed, and so is the missing `pre_seal.json` with a seal from another dataset version. **For the lead before landing:** the form of point 2, and limit 40.

Base: `7569cf91bf116aca399faae009f5898c01c10da6`
Proof and scratch folders: none kept (`/var/tmp/s819a.MJ2OvC` removed at the end of the job).

## The five points

- **Owner requirement:** M1 item 27; his yes of 2026-12-24 12:14 PM that one draw is never sealed twice in the loop; his yes to this round, 4:17 PM: "yes for more round on item 27, to fix Beta's two points and add the check before sealing".
- **What exists:** s812a's package and its refusal `CYCLE_RECORD_UNREADABLE`.
- **Exact gap:** limits 35, 36 and 37 of `READY_i27_s812a.md`.
- **Why reuse is not enough:** that refusal stood only at the first read of `decision.json` and at `pre_seal.json` on an answered day.
- **Smallest action:** the same refusal at the other reads. No new option, setting, record, reason or refusal code; one small helper, `_c13_or_refuse`.

## Beta's seven answers

| Question | Beta | What became of it |
|---|---|---|
| Q1 both records lost | SUGGESTION | **Built in part:** a ledger line for this draw, from any version, now stops the cycle before Step 6. Receipts without a line stay a limit (27) |
| Q2 cut ledger, excess receipts | SUGGESTION | Not built: limits 27 and 30 |
| Q3 older folder | SUGGESTION | Not built: limits 8 and 17 |
| Q4 editable records | NO OBJECTION | No change: limits 12, 13, 21, 23 |
| Q5 lost or unreadable decision | **OBJECTION, LIVE** | **Closed** (findings 2 and 4), and the neighbouring reads with it (35 to 37). Left: limits 39 and 41 |
| Q6 operator's words | **OBJECTION, LIVE** | **Closed** (finding 3): the words are corrected and tested |
| Q7 off | NO OBJECTION | Measured again: equal to main |

Finding 1 (records the request left out) asks for no code; the next request should name them.

## What changed since s812a

Lines of `agents/watcher_loop.py` with this package (32 lines added, 22 removed since s812a).

1. **Limit 35, `c13_result.json`.** An error of the reading is the refusal at each read (`:1597`, `:1667`, `:2204`). Three places that would have written it down as a stop, or as a refusal line of the commands, now let it through (`:1575`, `:1680`, `:2645`). Missing and malformed are as before.
2. **Limit 36, `pre_seal.json`.** An error of the reading with `decision.json` whole is the refusal (`:1690`). When the record is missing or malformed, `seal_class` now looks for this draw in the whole ledger (`:961`).
3. **Limit 37, the later reads of `decision.json`.** Same refusal just before Step 6 (`:2592`), before `pending.json` (`:2246`) and right after the decision was written (`:2588`). That was fewer lines than handing the first bytes on.
4. The refusal's text now says "After this error no step was run and nothing was written", which is also true of `--approve-loop` (limit 38 of s812a).

An error at the read right after the decision was made leaves `decision.json` and `grade_check.json` of the same start on disk: they were written before the error. The next start uses them.

## For the lead: the form of point 2

The brief asked for s812a's ledger look to stand one place earlier, with no new line beside the move. It is not a plain move. The 8 lines of the look are gone, and one condition in `seal_class` does the same work for both cases. Two things follow:

- **Both records gone and a seal from another version** now ends in the stop `readback_mismatch`. s812a refused every start there. Putting the two files back gave that same stop, so no way forward is lost.
- **A line from before the cycle** (limit 40). If someone sealed the open draw by hand, outside the loop, and the loop is then killed before `pre_seal.json` is written, the next start stops for good. Main runs Step 6 there and the draw has two lines. This cycle itself had sealed nothing, but the draw was sealed. I kept it because of the owner's yes that one draw is never sealed twice; if the brief's "a start in which nothing was sealed" was meant to cover this case, line 961 goes back to its old form and the missing `pre_seal.json` stays open.

Inside the loop I found no way to that second case: the same draw published again as a new version stops as `version_gap` before Step 6, on main too (`logs/p4_new.txt`).

What a waiting request prints (as in s812a):

```text
A rejection can stop the loop for good: if the next draw is out before the seal of a rejected request is finished, every new start is refused.
Do not reject while the loop is stopped by a stop switch, or when the seal cannot be finished before the next draw is out. Leave the request waiting.
To reject the request, run this line in the workspace folder, then start --loop again with the same options as before:
<reject command>
The loop must print this cycle as COMPLETE before the next draw is out. If it does not, start nothing and show the cycle to the operator.
Once the next draw is out, do not use the reject line. If the request still waits, use this line. It marks the request stale; that draw is not counted:
<approve command>
Then start --loop again with the same options as before.
If this line is refused because watcher_policies.json changed or was switched off, put the file back exactly as it was and run this line again. Not the reject line.
If it is refused because of a stop switch, leave the request waiting. Who may lift a stop stands in docs/WATCHER_HALT_RUNBOOK.md.
```

## Not built: the receipts half of point 4

Left out in s812a, because it could refuse a start in which nothing was sealed; it stays out here, as the brief says. Without it, Step 6 runs again in 14 of the 52 cases (limit 27).

## The probes

| | Main | s812a | This package |
|---|---|---|---|
| One read error of `decision.json`: stops for good | 10 of 20 | 10 of 27 | **0 of 27** |
| ... of `pre_seal.json`: two lines for the draw | 2 of 14 | 2 of 17 | **0 of 17** |
| ... of `c13_result.json`: stops for good | 6 of 6 | 16 of 17 | **2 of 17**, both with the switch off |
| ... of `context.json`: stops for good | 8 of 16 | 13 of 23 | 13 of 23 (not changed) |
| ... of `pending.json`: stops for good | not reached | 1 of 1 | 1 of 1 (not changed) |
| `pre_seal.json` missing or malformed: two lines | 4 | 6 | **0** |
| Both records lost, 52 cases: Step 6 again / two lines | 34 / 20 | 14 / 0 | **14 / 0** |

Main has fewer reads because it makes no regime request. "Stops for good" leaves out days that stop without the error as well. On main, read errors of `decision.json` also gave two lines in 4 cases. The s812a figures in the last row are from its READY; the rest was run here (`logs/p3_*.txt`, `logs/y1_*.txt`).

An ordinary restart without a seal goes on as before (G54, G56, `logs/p1_new.txt`).

## The package

`package_i27_ans2.diff` is item 27 whole on this base. `delta_since_s812a.diff` and `delta_since_beta_r1.diff` hold the steps. Each applies on a fresh tree of its own starting state with no moved hunk and gives the tested files (`logs/apply.txt`).

| File | +/- | Lines | sha256 before | sha256 after |
|---|---|---|---|---|
| `agents/watcher_loop.py` | 496/44 | 2826 | `247a886c58555f9b9f289bd8c12d3f40042176b0ca9c2753ba232633ca8c575a` | `0ec82def59e8adfeb14df1e52aaebadfbd21a05d422677b73219a7a70fb3298c` |
| `tests/test_watcher_loop_lane_a.py` | 1342/9 | 3452 | `9f14fece7ef95e1f97f27bddb103ec1a922975cc094e777956ff909e6fbc0a48` | `0ce6131b6ea892d63cd76fb7e920aa2a4007d0d3fb495bf6986904655cd5167c` |
| `tests/test_b140_loop_staged_name.py` | 91/4 | 993 | `c9f439d20e26f123ebf9d6eaa93bed8ae2d104a37f860ab2c20f099db4f33dff` | `e03e6e3744025c45ea709e4368f3f6c78adfa742a7ce3b7e7eb847d7c1866c6e` |
| `tests/test_loop_entry_replay.py` (as Beta read it) | 232/46 | 854 | `7701314d314fe9d0dddc8b65ffd06ff943fc8fbcac2cf1fc94c9c949111e80ee` | `5708548c02d72cbffb82688128b94b73ca518ad702953f79738b5fff2d69e393` |
| `watcher_policies.json` (as Beta read it) | 4/0 | 222 | `b987dc62a0ca7b028e03cdceb695bb113bf8925fcf96efbcac8aa7a107b5e58d` | `70db205118f4eadce14aa11cfcbc773827f9edb9e0477878a0d4f5fbf840ef33` |

## Tests

| Gate in Lane A | On s812a's code | Now |
|---|---|---|
| G54 (reworded), both records gone, seal of another version | red: refused, not stopped | green |
| G55, one error at each read of `c13_result.json`, and in both commands | red: `BINDING_MISMATCH` | green |
| G56, `pre_seal.json` unreadable, missing or malformed | red: sealed again | green |
| G57, later reads of `decision.json` | red: `BINDING_MISMATCH` | green |

| Suite | Passed |
|---|---|
| `test_watcher_loop_lane_a.py`, whole | 40 of 40 (33 on main) |
| `test_b140_loop_staged_name.py` | 38 |
| `test_walk_forward_gate_loop_hook.py` | 17 |
| `test_dataset_histories.py` | 60 |
| `test_why_report_flags.py` | 32 (main 32) |
| `test_watcher_halt_persistence.py` | 59 |
| `test_watcher_trigger_approval.py` | 88 |
| `test_watcher_b109_round_a.py` | 139 |

- **Planted faults:** 30 of 30 caught: MA05 and MA63 to MA91, of which MA82 to MA91 are new (`logs/planted_faults.txt`). Lane A's faults from before the package, other than MA05, were not run.
- **Off:** 42 scenarios with the switch off, without the setting and without the file, ordinary restarts included. Every printed line and every file equals main once times, process numbers, hashes and folder names are replaced (`logs/x1_compare.txt`).

## Limits

Numbers as in `READY_i27_s812a.md`. Main is no worse unless it is said.

1. Approval never starts the full rerun: it answers `REGIME_DISPATCH_UNAVAILABLE` until B175 and the open hash items (B35) are settled.
2. With the shipped thresholds the trigger cannot fire in a loop that runs only Step 6, because the survivor count never changes there.
3. A regime that arrives during Chapter 13's cooldown is not seen.
4. A regime day that ends with a note is not proposed again later.
5. If the policy changed after the proposal was saved, the request still waits; it can be rejected in time, and approved only after the file is put back exactly. Changing `trigger_approver` in the same file counts as a change.
6. A regime day with damaged grading evidence, or with a fixture or gate request that also matches, stops the loop.
7. If the node list in the workspace marker is edited during a cycle, that cycle stops, as on main.
8. The link to an earlier rejection says `unknown` when an older cycle folder was tidied away or is damaged, **except when that folder may not be read: then limit 17 holds**.
9. The link can name a very old rejection.
10. The start line says only that `--loop-histories pinned` is missing.
11. The printed command names the Python of the machine that printed it, and works in the workspace folder only.
12. The hash inside `decision.json` shows only that the file agrees with itself: a person who edits it, recomputes the hash and removes `pending.json` can turn a proposal into a note, and `cycle.json` keeps the false reason.
13. `approval.json` carries no hash: a hand-written `REJECTED` seals `[6]`, and a hand-written `APPROVAL_STALE` skips that day's prediction. Main's code reads it; this package also uses it for regime requests.
14. Lane A's planted fault MA57 finds no text to change, on main as well.
15. A rejected request whose draw comes out before the seal is finished stops the loop for good, **also when the rejection and the start were in time but a stop switch held the loop**; the words now say so.
16. A stale request costs that draw's counted grade.
17. An older cycle folder that may not be read crashes a regime day with a `PermissionError` at every start; giving the right back, or switching off, lets the day finish.
18. Six of s776a's 18 planted faults are caught by no test (X01, X03, X06, X07, X08, X12).
19. A policy change between the policy check and the write of `decision.json` leaves a request that can only be rejected while the file stays changed.
20. A record that is a JSON list, number or string can crash the loop with a traceback; nothing is sealed twice.
21. A forged link to an earlier rejection is printed as it stands, line breaks included; it can misstate the history but cannot start the full rerun.
22. Lane A's G03 is unsteady on both trees; it was green here.
23. With the switch off, a `decision.json` that is `{}` or another cycle's completes a sealed cycle without a word; the seal is real and single, but the link to its decision is missing or wrong. Main does the same.
24. A rejected and sealed day whose `decision.json` is missing or malformed ends `COMPLETE_RECOVERED` with no decision hash: the seal was checked, where the decision came from is not recorded.
25. "The same options as before" includes `--loop-primary-k`; without it the start is refused.
26. `scripts/make_loop_workspace.py` needs `create --source --workspace`.
27. Not every visible trace of a seal is noticed: with both records lost, Step 6 runs again in 14 of the 52 cases and the day ends `COMPLETE` without a word; in 7 of them a receipt without its ledger line is still there and is not looked at.
28. With the ledger and the receipts both put back to an older copy, Step 6 runs again (3 of 3 cases, main the same); two such files can look exactly like "never started".
29. A `pre_seal.json` whose damage is **detected** keeps every start refused while `decision.json` is lost; damage that still reads as a record is not detected and can end in a stop for good (Beta: zero counts and no receipts part). With both records gone for good and a seal from another version, the cycle is stopped for good (`readback_mismatch`) and only a new workspace helps; s812a's version refused every start there instead.
30. A ledger cut below the size in `pre_seal.json`, or without its last line end, stops the workspace for good with `partial_seal`, though the file could be put back; a ledger gone on the second day stops it with `identity_mismatch`.
31. After a kill before any decision, a ledger that may not be read gives a refusal that mentions `decision.json` and `pre_seal.json`; the words now say "if they were there before".
32. Outside replay only, which the loop refuses today: item 17's last check hides about 1 in 100 request ids, and the printed command is then useless.
33. Outside replay only: the refusal shows the label even for a released version.
34. Everything ran on made-up draws on the CPU; nothing here measures hit rate.
35. **Closed.** With the switch on, a read error on `c13_result.json` no longer stops the cycle; the start is refused and the next one goes on.
36. **Closed.** With `decision.json` whole, `pre_seal.json` unreadable, missing or malformed no longer leads to a second seal.
37. **Closed.** A read error at a later read of `decision.json` no longer stops the cycle.
38. **Closed by words:** the refusal now speaks only of the time after the error (read in the code; the `--approve-loop` case itself was not run).
39. One read error on `context.json` (13 of 23 reads) or on `pending.json` of a waiting day still stops the loop for good; nothing is sealed twice.
40. If the open draw already has a line from another version, sealed outside the loop before the cycle began, an undisturbed day seals it again, as on main; after a kill before `pre_seal.json` the loop stops for good instead.
41. With the switch off, a read error on `c13_result.json` while the decision is being made stops the cycle for good, as on main (2 reads in the probe).

**`context.json`, not changed.** At its first read main takes the error for "no context", gives the cycle up, and the next cycle stops with `grade_not_counted`; the same rule would take 1 changed line (`:1562`). At its second read main goes on without the record and ends in a `TypeError` that writes nothing, or, on a day before `pending.json`, this package stops with `BINDING_MISMATCH`; the same rule would take 1 changed line (`:2551`). The commands read it once more (`:2630`), 1 line as well. `pending.json` would take 1 or 2 lines. These counts are from reading the code; none was built.

## Item 27's places on item 17's list

`tests/test_b140_loop_staged_name.py` points here for the reasons.

| Place | Reason |
|---|---|
| `_record_refused`, also reached from `_c13_or_refuse`; the regime lines of `write_pending`, `approve`, `reconcile` (under `COVERED`) | print a path, an error's text, or a link from a saved record; tested there |
| `regime_audit`; `_approval_preamble`, `STOP_PRESENT` | fixed sentences |
| `_seal_without_decision`, `self.out` | fixed sentences and one of three fixed phrases |
| `_replay_decision`, its codes, `hold` and `self.out` | a fixed code, a fixed sentence, the cycle id |
| `run`, `self.out` | the setting's name and a fixed sentence |
| `reject`, `self.out` | the cycle id and fixed sentences |
| the two `ValueError`s of `_seal_without_decision` | caught, and go out through `_record_refused` |

## Still to run in the landing proof

1. `tests/test_loop_entry_replay.py` first: the package changes it, and it has never run with the package (forbidden in this job).
2. The suites of s797a not run behind items 45 and 17: `test_walk_forward_gate_apply.py`, `test_b179_no_final_before_target.py`, `test_b183_ledger_header.py`, `test_watcher_dispatch_nollm_notify.py`, `test_watcher_retries_zero_r18.py`, `attack2_item7/test_io_apply.py`, `test_attack_s519a.py`, `test_proof_select.py`, `test_walk_forward_gate_blind.py`, `test_watcher_b109_loopback.py`.
3. `test_b136_step5_all_families_failed.py`, `test_step3_history_guard.py`.
4. An attack by someone who did not write this change: none has read it yet.

## To-do line numbers on `7569cf9`

`docs/TODO_CONSOLIDATED.md`: B223 `:222`, B35 `:355`, B129 `:450`, B140 `:461`, B166 `:487`, B175 `:496`, B202 `:523`, B224 `:544`, B226 `:545`, B230 `:548`, B225 `:549`, B231 `:550`, B232 `:551`. The row number for item 27 is the lead's to give.
