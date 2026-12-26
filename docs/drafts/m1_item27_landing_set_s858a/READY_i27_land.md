# M1 item 27: landing set behind the join (s858a, 2026-12-25)

**What TFM can do now.** A day of WATCHER's loop that broke off goes on after a read error, a damaged record or a kill, and in the attack's runs none of these gave a draw a second line in the ledger (a draw that a person sealed by hand beforehand is still sealed again, limit 40); in a practice run the advice names the practice commands. With the switch at `replay` (it ships `off`) a regime day is recorded and put to a person; the full rerun it asks for waits for item 16's second round.

**The refit, in one paragraph.** This is s853a's set (never landed), moved behind the join of the learning loop with WATCHER's approver (items 25 and 31), which lands before it. The join and item 27 wrote at the same three places, so the old package no longer applied. (1) The text at the top of `agents/watcher_loop.py` (`:15-20`): the join's lines on the owner's amendment stay whole, and item 27's two lines on the regime day stand behind them in the place of the old "waits for item 7" line. (2) `decide()` (`:1282-1286`): item 27's new signature and body are as before; its short description now also says what the join's said, that `_watcher_retrain` may hand a Chapter 13 request to WATCHER's approver before a `[6]` runs. (3) `tests/test_b140_loop_staged_name.py` (`:940-945`): the list of raises holds the join's three and item 27's six (`RECORD_REFUSED`), compared sorted, as the join does. Places 1 and 2 are text only; place 3 is a test. s855a's proposal was right and is taken byte for byte. **No program line differs from s853a's package** (`records/REFIT_s858a.txt`): the 39 functions that only item 27 changes are those of the old set, the four that only the join changes are the join's, and `run_steps`, which both change, has both changes.

## Prior record

**Searches run** (s858a, worktree HEAD `7e81968`). "The record set" = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange`.

- `/bin/grep -rl -i -F -- "<word>" <the record set>` for `item 27`, `ITEM27`, `loop_regime_search`, `m1_item27`, `_watcher_retrain`, `is_practice_workspace`, `November 30 record-only`. Hits: Beta's request and review of item 27, `docs/exchange/LEDGER.md`, and `docs/exchange/from_beta/X-M1-ITEM16_R1_BETA_REVIEW.md` (names item 27; file name only, not read). The last three words: none, so the join is not on main and has no record there.
- `git ls-tree -r --name-only HEAD -- docs/drafts | grep -iE 'item27|i27_|s853a|s855a'`: none.
- s853a's searches: in its READY, not repeated.

| Item | Label |
|---|---|
| The package, Beta's answers, limits 1 to 52 | ALREADY RECORDED (`records/`, s853a's set; not on main) |
| The owner's amendment of 2026-12-25, 1:21 PM, which the texts quote | ALREADY RECORDED (`order/2_join.diff`); the ruling file was not read |
| The refit, limit 53, this set | NEW |

CHANGES A RULING: nothing. **Not searched:** the hosts, SER8, the rigs, the private repository, `logs/` (the owner's ruling file), project files outside the repository, the relays' own test files, the records of items 20 part b, 26 and of the join (only their diffs were given).

## What lands

`package_i27_land.diff` (sha256 `fff3e357…`), seven files; s863a put the seventh into s858a's package (`87a3eca4…`), whose six files are unchanged: `tests/test_practice_streams.py` lists who may name the practice programs, and this package's two message texts (`agents/watcher_loop.py:386`, `:1891`; nothing is imported there) make `agents/watcher_loop.py` one of them. Base: main `7e81968` with `0_i20b.diff`, `1_i26.diff` and `2_join.diff` beneath, in that order. Each of the four passes `git apply --check --whitespace=error-all`. This one and the join have no offset; items 20 part b and 26 apply with line offsets (13 to 96 lines), no fuzz.

| File | Lines | Against s853a |
|---|---|---|
| `agents/watcher_loop.py` | +511/−49 | description of `decide()` two lines longer; no program line |
| `tests/test_b140_loop_staged_name.py` | +91/−4 | the list of raises written in the join's form |
| `tests/test_watcher_loop_lane_a.py` | +1,342/−9 | same lines |
| `tests/test_loop_entry_replay.py` | +232/−46 | same lines |
| `tests/test_practice_loop_item54.py` | +48/−5 | same lines |
| `tests/test_practice_streams.py` | +1/−1 | not in s853a (s863a) |
| `watcher_policies.json` | +4/−0 | same lines |

**Both ways.** Without the join the old package (sha256 `9946cb59…`) still applies: on `7e81968` alone with no offset, and with items 20 part b and 26 beneath with one offset of 10 lines in `watcher_policies.json`. Behind the join the old one is refused at two hunks (`agents/watcher_loop.py:7`, `tests/test_b140_loop_staged_name.py:860`). The new one is refused where the join is missing. So: join first, this package; no join, s853a's set.

**Beside item 26.** Its `retrain_swap` block stands at `watcher_policies.json:61`, away from this package's block (`:215-218`): no clash.

Sums and line counts after the landing: `landing_paths.txt`.

## What TFM does with it that it could not before

1. When a cycle of WATCHER's loop broke off, a read error of `decision.json`, `pre_seal.json` or `c13_result.json` now refuses that start with `CYCLE_RECORD_UNREADABLE` and leaves everything as it was, where main stopped the workspace for good in 10 of 20 such reads of `decision.json` (`agents/watcher_loop.py:1752` `_read_or_refuse`, `:1763` `_c13_or_refuse`, `:1887` `_record_refused`).
2. When `decision.json` or `pre_seal.json` is lost or damaged after the draw was sealed, the loop finds the seal in the whole ledger and does not run Step 6 a second time (`:1000` `seal_class`, the condition at `:1041`; `:1849` `_seal_without_decision`): in l146a's 117 damaged-file cases no draw got a second line, against 34 on main.
3. A kill anywhere from the grade to the release gave no second line and no second receipt in l146a's runs, and outside the seal's own write the draw ends sealed once and the next day runs.
4. With the switch at `replay`, a Chapter 13 regime proposal in a replay workspace with pinned histories is recorded (`decision.json`, `pending.json`, the link to an earlier rejected request) and put to a person with the reject and approve lines and the words Beta asked for (`:2452` `write_pending`, `:2294` `_regime_action_hint`, `:2241` `_prior_rejected_regime`).
5. The full rerun such a day asks for is held, so it can be asked and answered but not started: `run_steps` answers `REGIME_DISPATCH_UNAVAILABLE` for the full step list (`:2478-2479`) and so does `--approve-loop` (`:3079`).

In a practice run (item 54), in addition:

6. A record that cannot be read names the file, says to run `scripts/practice/run_practice_loop.py run` again with the same options, and says what to do if the file cannot be put right (`:1887-1902`); every start repeats it and writes nothing.
7. A cycle stopped with `partial_seal` or `readback_mismatch` gives the recovery advice with its command, `python3 scripts/practice/run_practice_loop.py setup`, the first and the second time (`:384-390`, `:1694`, `:1877`, `:2208`).

## The four cases of item 54

With item 27 as s828a had it, four cases of `tests/test_practice_loop_item54.py` were red. l180a, case by case:

| Case | Where the fault was | What was done |
|---|---|---|
| 1, 2. Stop between steps, `[workspace]` and `[main]` | the test: it handed over the step list `[3, 5]`, which nothing in the program does | it hands over `[3, 5, 6]` |
| 3. Step 3's row stamps | the test: the list `[3, 5, 4, 6]` | `[3, 5, 6]` under the real rule, then `[3, 4, 5, 6]` with the rule widened inside the test |
| 4. Advice after a broken-off grade | the red itself: the test's stand-in had no ledger and an empty `context.json` | the stand-in has them; both old checks stand |

**Beside case 4 the program had a real fault, corrected:** item 27's texts told a practice run to "start --loop again", which a practice workspace refuses (`PRACTICE_REQUEST_REQUIRED`), and named `scripts/make_loop_workspace.py`, the wrong tool there. Outside practice every text is as before. No step, state, code or file record changed. The file was then 46 passed; behind the join, which adds tests to it, it is 65 passed (s858a).

## What acts at once, with the switch off

The switch is `loop_regime_search.mode` (`watcher_policies.json:215-218` on this base; a missing block means off). **With it off, points 1 to 3, 6 and 7 act at once.** Everything else with it off is as on main: l146a's 22 calls with the shipped policies and s819a's 42 scenarios gave the same exit codes, messages and files after replacing times, process numbers, hashes and folder names. The difference is on purpose and only on broken-off days with a damaged or unreadable record or a hand line, where main seals twice or stops and this package refuses or stops. **The switch adds** points 4 and 5, the regime day.

## What forbids ON

On the first regime day the loop waits for a person, and even an approval in time answers `REGIME_DISPATCH_UNAVAILABLE`, so no later draw is sealed (l146a, point 7), until item 16's second round can start the full rerun (`records/READY_i27_s819a.md`, limit 1: B175 and the open hash items, B35). **The run that turns it on** is the first loop run after that round has landed, with the owner's yes, in a replay workspace with pinned histories. This landing switches nothing on.

## Who built, attacked and read it

- **Built** by Claude: s812a, s819a (owner's yes, 2026-12-24 4:17 PM: "yes for more round on item 27, to fix Beta's two points and add the check before sealing"); joined with item 54 by s828a; the four cases and the practice advice by l180a.
- **Attacked** by l146a on `7fae296`: BREAK 0, GAP 5, NIT 5. That was before s828a and l180a.
- **Reviewed** by Beta, X-M1-ITEM27 R1, on s812a's first form: Q5 and Q6 OBJECTION (LIVE), both closed in s819a; Q1 SUGGESTION, built in part; Q2 and Q3 SUGGESTION, not built (limits 27, 30, 8, 17); Q4 and Q7 NO OBJECTION. Not binding; Beta has not read the later rounds.
- **Read** by the lead: l180a's correction (brief of s853a).
- **Refitted** behind the join by s858a, from s855a's proposal. No attack has read the refit; it changes no program line.

## Every stated limit

Numbers as in `records/READY_i27_s819a.md`; none fell away. Places are lines of `agents/watcher_loop.py` after this package. Main is no worse unless it is said.

1. Approval never starts the full rerun: it answers `REGIME_DISPATCH_UNAVAILABLE` (`:2479`, `:3079`) until B175 and the open hash items (B35) are settled.
2. With the shipped thresholds the trigger cannot fire in a loop that runs only Step 6, because the survivor count never changes there.
3. A regime that arrives during Chapter 13's cooldown is not seen.
4. A regime day that ends with a note is not proposed again later.
5. If the policy changed after the proposal was saved, the request still waits; it can be rejected in time and approved only after the file is put back exactly, and a change of `trigger_approver` in the same file counts.
6. A regime day with damaged grading evidence, or with a fixture or gate request that also matches, stops the loop.
7. An edit of the node list in the workspace marker during a cycle stops that cycle, as on main.
8. The link to an earlier rejection says `unknown` when an older cycle folder was tidied away or is damaged, except when that folder may not be read (then limit 17).
9. The link can name a very old rejection.
10. The start line says only that `--loop-histories pinned` is missing.
11. The printed command names the Python of the machine that printed it and works in the workspace folder only.
12. The hash inside `decision.json` shows only that the file agrees with itself: an edit with a recomputed hash and `pending.json` removed turns a proposal into a note, and `cycle.json` keeps the false reason.
13. `approval.json` carries no hash: a hand-written `REJECTED` seals `[6]`, a hand-written `APPROVAL_STALE` skips that day's prediction; main reads it too.
14. Lane A's planted fault MA57 finds no text to change, on main as well.
15. A rejected request whose draw comes out before the seal is finished stops the loop for good, also when the rejection and the start were in time but a stop switch held the loop; the words say so.
16. A stale request costs that draw's counted grade.
17. An older cycle folder that may not be read crashes a regime day with a `PermissionError` at every start; giving the right back, or switching off, lets the day finish.
18. Six of s776a's 18 planted faults are caught by no test (X01, X03, X06, X07, X08, X12).
19. A policy change between the policy check and the write of `decision.json` leaves a request that can only be rejected while the file stays changed.
20. A record that is a JSON list, number or string can crash the loop with a traceback; nothing is sealed twice (l146a: `[]` as `decision.json` crashes at each start).
21. A forged link to an earlier rejection is printed as it stands, line breaks included; it cannot start the full rerun.
22. Lane A's G03 is unsteady on both trees.
23. With the switch off, a `decision.json` that is `{}` or another cycle's completes a sealed cycle without a word; the seal is real and single, its link to a decision is missing or wrong; main does the same.
24. A rejected and sealed day whose `decision.json` is missing or malformed ends `COMPLETE_RECOVERED` with no decision hash.
25. "The same options as before" includes `--loop-primary-k`; without it the start is refused.
26. `scripts/make_loop_workspace.py` needs `create --source --workspace`.
27. With both records lost, Step 6 runs again in 14 of 52 cases and the day ends `COMPLETE` without a word, no second line; in 7 a receipt without its ledger line is not looked at.
28. With the ledger and the receipts both put back to an older copy, Step 6 runs again (3 of 3, main the same).
29. Detected damage of `pre_seal.json` keeps every start refused while `decision.json` is lost (both empty or cut: also when nothing was sealed); damage that still reads as a record can end in a stop for good; both records gone with a seal from another version stops for good (`readback_mismatch`), and only a new workspace helps.
30. A ledger cut below the size in `pre_seal.json`, or without its last line end, stops the workspace for good with `partial_seal`; a ledger gone on the second day stops it with `identity_mismatch`.
31. After a kill before any decision, a ledger that may not be read gives a refusal that mentions `decision.json` and `pre_seal.json` "if they were there before".
32. Outside replay only (refused today): item 17's last check hides about 1 in 100 request ids, and the printed command is then useless.
33. Outside replay only: the refusal shows the label even for a released version.
34. Everything ran on made-up draws on the CPU; nothing here measures hit rate.
35. to 38. Closed in s819a (`c13_result.json` with the switch on; `pre_seal.json` with `decision.json` whole; the later reads of `decision.json`; the words of the refusal).
39. **Made whole (l146a G3):** one read error stops the loop for good, with nothing sealed twice, on `context.json` (13 of 23 reads; `:1701`, `:2939`, `:3023`), on `pending.json` of a waiting day (`:1709`), and with the switch on also on the audit `c13_request_audit_only.json` (15 of 25; `:1274-1275`, `:1407`), `grade_call.json` (5 of 5; `:1424`), `train_history.json` and `holdout_history.json` (5 of 5 each; `:2390-2397`), on a waiting day, a day cut off before its request and a rejected day not yet sealed.
40. **Made whole (l146a G1):** when a person sealed the open draw by hand before the cycle, an undisturbed day and a kill after `pre_seal.json` seal it again (two lines, as on main), a kill before `pre_seal.json` stops for good, and a hand line of the same version with another k also stops for good with `partial_seal` (`:1041`); a hand line after the kill never leads to a second line.
41. With the switch off, a read error on `c13_result.json` while the decision is made stops the cycle for good, as on main (2 reads in the probe; `:2411-2424`).
42. **G5 (from l146a):** a kill in the middle of the ledger line, or between the line and its receipt, stops the workspace for good with nothing sealed twice, as `seal_class` means it; a read error on the receipts file inside the seal's own write does the same (9 of 45, with either switch; `pool_contract.py:482`, not changed by the package).
43. **G2:** killed after `decision.json` and before `pre_seal.json`, the loop prints only `STOPPED readback_mismatch` (`:1845-1846`) and the next start `LATEST_CYCLE_STOPPED ...; operator decides` (`:1695`); the advice to delete nothing, show `cycle.json` and make a new workspace (`:1875-1884`) is printed only when `decision.json` is not there. In a practice run the stop now carries the practice advice (`:1694`, `:2208`).
44. **N1:** with a hand seal of the same version and no `decision.json`, the loop says "the ledger already holds this cycle's finished seal" (`:1874`); it was the person's.
45. **N2:** "the next start goes on" needs a next start: the refusal ends the running loop, and nothing in the package starts it again; in a practice run the refusal names `scripts/practice/run_practice_loop.py run`.
46. **G4:** four changed lines are held by no gate of Lane A: L01 (without `pre_seal.json`, a line of another k is not looked for), L03 (`c13_result.json` without read right counts as lost), L14 (two durable grades accepted), L18 (an approved cycle completes without its decision hash).
47. **N5:** the order "First" before "Then" in the refusal can be spoilt without a red test (L24).
48. **N3:** the texts of planted faults MA67, MA75, MA76 and MA77 stand in four places and hit the right one because it is the first; still true behind item 54 (`records/PLUS_MINUS_PROOF.txt`, section 6); l180a counted all 80 texts as often as before.
49. The comment at `tests/test_b140_loop_staged_name.py:887` names `docs/drafts/m1_item27_answer2_s819a/READY_i27_s819a.md`; this set lands that file as `docs/drafts/m1_item27_landing_set_s858a/records/READY_i27_s819a.md`, so the cite does not resolve unless the lead also lands it at the named path.
50. **New (l180a):** with `loop_regime_search` at `replay` in a practice workspace, the texts of the regime day (`:2301-2309`, and `reject`) still say "start --loop again", which a practice workspace refuses; read, not run; it belongs to item 16's second round.
51. **New (l180a):** the kept practice test covers three of the seven kinds of break that l180a ran, and `readback_mismatch` has no test of its own (it shares its line with `partial_seal`).
52. **New (l180a):** no independent attack has read l180a's correction (17 lines added, 7 removed in `agents/watcher_loop.py`, all advice text and the choice of it); the lead has read it.
53. **New (s858a), from the join, not from this package:** `_watcher_retrain` reads `decision.json` with its own reader (`:2571`), not with `_read_or_refuse`. One made-up read error there ended that start of the practice run with code 2 and nothing sealed, without the words `CYCLE_RECORD_UNREADABLE`; the same command again sealed both draws once. The same with and without this package.

What l146a found and is not closed (limit 39, G2 outside practice, G4) goes by name to M1 item 16, third round; it is in the new row.

## The proof so far (s858a, the Kamrui, CPU, one process at a time, under 4 GB)

On `7e81968` + the three + this package: Lane A 40 of 40, G21 included; `test_b140_loop_staged_name.py` 38 passed; `test_practice_loop_item54.py` 65 passed (48 and 17, in two parts); `test_retrain_histories.py` 234; `test_item50a_step6_same_bytes.py` 55; `test_stage_release_k3.py` 15 of 15 and its control, with `K3_BASELINE_REV=cbe9799`; `test_watcher_trigger_approval.py` 248; `test_why_report_flags.py` 32. **Not run:** `tests/test_loop_entry_replay.py` (VM101 only), owed before the landing.

Planted faults, one for each refitted place, 3 of 3 red. Places 1 and 2 are text, which no test reads, so the fault was put into what the text says: (1) the hand-over line in `run_steps` taken out: `test_refused_retrain_goes_on_with_the_old_model`, both cases; (2) `decide()` lets a Chapter 13 request lengthen the list: Lane A G15 and `test_at_person_the_cycle_is_as_before`; (3) `RECORD_REFUSED` taken out of the list: `test_7_every_site_is_listed`. A wrong word in the two texts themselves would turn no test red.

## The landing

**The ordinary way, no path by hand.** None of the paths is in `HAND_LANDED_FILES` or under `HAND_LANDED_DIRS` (`scripts/owner_land.py:86-87`), nor in `GOVERNED_FILES` (`scripts/gate12_parity_gate.py:174-185`). One commit: `owner_land.py --worktree <landing tree> <the paths of landing_list.txt> -m "<message>"`.

1. After items 20 part b, 26 and the join are on main, on a fresh clone: `git apply --check -v --whitespace=error-all package_i27_land.diff`; then apply, and compare the sums of `landing_paths.txt`, all seven. If one of the three landed in another form than the diff given here, the sums of the files it shares with this package differ and the finisher writes the new ones.
2. The to-do list, behind item 26's and the join's edits: `python3 todo_edit_i27.py docs/TODO_CONSOLIDATED.md <new file> --date <day> --prev <hash of the landing before> --final`, then put the new file in its place. It takes the next free row number and fills in every "this commit" that the landings before left. **If more than one landing left "this commit" open, all get the one hash of `--prev`:** each landing's own edit must have filled in the one before. Tried on `7e81968`'s list and on that list with two stand-in rows for items 26 and the join (their edits were not given); there it took B237.
3. The proof: `PROOF_LIST_i27.md`; then `PROOF_RECORD.md` here, one path more in both path files and in `SHA256SUMS`.
4. Proof and scratch folders are removed after the byte check (proof routine item 5).

**Commit message (proposal):**

```
M1 item 27: a day of WATCHER's loop that broke off goes on after a read error, a damaged record or a kill and does not seal the draw a second time (limits in the record), and a regime day is recorded and put to a person behind loop_regime_search.mode, shipped off; in a practice run the advice names the practice commands (Claude s812a, s819a, s828a, l180a, refitted behind the join by s858a; attack l146a BREAK 0, before l180a; Beta X-M1-ITEM27 R1, its two live points closed; new row in the to-do list; record docs/drafts/m1_item27_landing_set_s858a)
```

No real Step 1 to 6 run, no rig and no GPU job has run this package.

## Records not on main

Beta's review names `docs/drafts/m1_item27_beta_r1_20261224/`; s819a's READY names `delta_since_s812a.diff`, `delta_since_beta_r1.diff` and its `logs/`; l180a's papers name `docs/drafts/m1_item27_with_54_l180a/`. The line places inside `records/` are those of their own day. s828a's and s853a's sets do not land if this one does; s853a's lands instead if the join does not.

Base: c6ed5ce6d3f01c82d09567149e9184a0e82b9dd1 (main), with the console's set (l220a), item 26 (l225a) and the join (s881a) beneath; the finisher writes the sha of main at the landing.
Proof and scratch folders: none (s858a's `/var/tmp/s858a.IY1J` is removed).

Nothing here measures hit rate.
