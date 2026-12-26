# READ l184a: the correction of items 43 and 35

**Verdict: BREAK 0, GAP 2, NIT 2. All five points are closed. Ready to land: yes, switched on as the package has it.**

- Neither gap loses a search or starts one without end. One was known before the correction. The other needs a read error directly after a write.
- What the owner should see first is not in the correction: **row B129 point (11), a Step 1 in which every trial is pruned halts WATCHER instead of opening the next search.** That is by reading, not by a run (section "Row B129").

Base: `534cc4983`, main `534cc4983`. `package_l179a.diff` applied on it without a refit. Input hashes: all match. W is `agents/watcher_agent.py` and RB is `tests/test_watcher_b109_round_b.py`, both with the package.
Proof and scratch folders: `/home/michael/l184a_scratch` and `/tmp/pytest-of-michael/pytest-20`, `-21`, `-22`, all removed at the end. No second tree was made; the package was taken out of this worktree again.

## Prior record

Searches, on `534cc49`, with P = `two starts|second start|loser|used-up range|failed window|window_settled|STEP2_OLD_PIN|no trial completes|all trials pruned`:

- `grep -rlE "$P"` over `docs/PROJECT_FILE_CATALOG.md` (0), `docs/TODO_CONSOLIDATED.md` (1), `docs/BACKLOG.md` (0), `docs/LEADS.md` (0), `docs/exchange` (9 files), and `docs/TB_RULING_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md` (6 files). I read these hits only as file names, except the to-do list.
- `grep -nE '^\| *(B129|B210) ' docs/TODO_CONSOLIDATED.md`: B210 in full, B129 up to its "BEFORE SWITCH-ON" list and that list. B94, B109, B136, B137, B175: first words only.
- `docs/drafts/watcher_b109_20261210/PACKAGE_B109_FINAL.md:90-160`, `READY_s216a.md:111`; `docs/drafts/b129_round_a_land_20261224/READY_round_a_r5.md:73-115`; both READY files of the package (`READY_l179a.md` in full, `READY_l168a.md` in part).
- `grep -rlE "l179a|_loopback_range_taken|l184a" docs`: nothing.

| Item | Label |
|---|---|
| GAP 1. Two starts on a failed window within milliseconds: the loser's halt file stops the winner | ALREADY RECORDED: `PACKAGE_B109_FINAL.md:136`, `READY_s216a.md:111`; row B129 point (11) |
| GAP 2. A start takes its own new search for another start's | NEW, opened by the correction |
| NIT 1. If the loser's second look fails, it still halts the winner | NEW |
| NIT 2. Two corrected lines, and a restart that names a version from the middle of the chain, have no behaviour test | NEW |
| A Step 1 in which no trial completes halts | ALREADY RECORDED: `PACKAGE_B109_FINAL.md`, table B; row B129 point (11) |

Nothing here changes a ruling. Not searched: `logs/` and the owner's ruling files, VM101, SER8, the rigs, the private repository, Gemini's review itself.

## What TFM can now do

A search that ends is followed by the next one by itself, now also in these cases:

| Case | Code | Test |
|---|---|---|
| A failed window gets its new search after any number of short runs | W:4855 | RB:930 |
| Of two or three starts on a used-up range one works and the others end, without a halt | W:4726, W:5024 | RB:956; three starts: my probe |
| A window settled at Step 5 starts the count of loop-backs again | W:1077 | RB:996 |
| The first command still works after several new searches | W:5330 | RB:1031 |
| A Step 2 that wrote nothing cannot pass because its old pin was unreadable | W:3663-3678 | RB:899 |

## 1. The five points

"Old" is the text before the correction. I ran my probes on both texts.

| Point | Read error in between | Cut off behind a write | A third start | Closed |
|---|---|---|---|---|
| 1. Old Step 2 pin | An unreadable file and a link that points to itself are refused; old: both passed. An absent file and a link to nothing count as absent, correctly | No new write | Does not apply | yes |
| 2. Failed window | Not forced. By reading, an error leaves the old note in place (W:4861) | SIGKILL behind the note, behind the take-over, before Step 1 and after Step 1, each with a run to Step 1 and to Step 3: 8 of 8 get exactly one new search, from the failed window's first seed. Old: 4 of 8 | Refused while a run is at work (RB:1092, RB:1111) | yes |
| 3. Used-up range | NIT 1 | SIGKILL right after the opening and right after its record: the next start goes on with the new search, count 0, no halt | Three at once, 5 of 5: one works, two end, no halt, one new search. Old: 5 of 5 halted | yes, for the used-up range; see GAP 1 |
| 4. The count | A changed settled line is not used and the older count of 3 stands, the safe side | SIGKILL right after the settled line: count 0 | Does not apply | yes |
| 5. Old version file | Not forced. By reading, the lookup is as unprotected as it was before | Writes nothing | Does not apply | yes |

## 2. Did the correction open something?

- **A failed window searched again without end: no.** A failed window is replaced once, by a search that counts. Killed runs in between do not change that.
- **A count that never reaches its cap: no.** After a settled window with count 0, windows without survivors gave three new searches and then the halt. Only a window that Step 5 passed, in a run with the switch off, writes such a line (W:4915, W:4624). One settled earlier does not reset (RB:1018).
- **A start that ends quietly although nobody else works: yes, in one rare case, GAP 2.**
- **A search followed by none that tells nobody: none found.** Every case I ran or read sends a text. The text of GAP 2 is wrong, though.

### GAP 1 (known, not from the correction): two starts on a failed window

Both read the note before either writes its own (W:4828 to W:4842). One opens the new search. The other finds another search selected and halts, and its halt file stops the winner.

- **By run,** with both held at that place: halted, one new search, the same on the old and the new text. The correction covers only the used-up range, by the condition at W:5024.
- **What is lost:** no search. WATCHER stands still until a person clears the halt.
- **How likely:** very low in an ordinary week. It needs two starts within milliseconds.
- **Smallest correction:** let W:5024 ask for every window taken up from an earlier start, not only for a used-up range, and word the text for both.

### GAP 2 (new): a start takes its own search for another's

The ledger commits the new search and then reads it back (`utils/step1_search_ledger.py`, last line of `open_search`). If that read fails, `_loopback_range_taken` (W:4726) sees a newer search and concludes that another start opened it.

- **By run,** with a made-up read error: no halt, START REFUSED, "another start has already opened the next one", next action "none: the other start goes on". Nobody is working. The old text halted with a CRITICAL text.
- **What is lost:** no search; the next start goes on with it. A person who believes the text does nothing.
- **How likely:** very low. It needs a failed read of the database directly after a good write to it, on a used-up range.
- **Smallest correction:** the new search already carries the process number of its opener (`opened_by_ref`, W:988). If that is this process, do not answer "another start".

### NIT 1: the second look fails

If the loser's look-up of the current search fails, `_loopback_range_taken` answers None (W:4733) and the loser halts the winner as before. By run, with a made-up error. It needs two starts at once and a read error together. Smallest correction: none needed; state it as a limit.

### NIT 2: lines without a behaviour test

See section 4, faults F2, F4 and F6. Smallest correction: one case each in RB:899 (a link to itself), RB:956 (the opener refuses for another reason, which must halt) and RB:1031 (a version from the middle).

## 3. An ordinary run

Ten made-up runs on the old and the new text: switch on and off, each with a healthy run of Steps 1 to 6, a failure at Step 1, a failure at Step 5, only empty windows, and a run of Steps 1 to 3. **Commands, decision log, texts and halts are the same in all ten**, once times, hashes, folder names, process names and the time-stamped Step 5 run id are taken out.

- **Switch on:** no difference in an ordinary run.
- **Switch off:** one difference is possible. Point 1 does not depend on the switch: an unreadable old pin now refuses Step 2 and halts, where the old text went on. That is what row B210 asks for.

## 4. Are the new tests real?

Six faults, one at a time, each against the whole of RB. 40 cases of `test_switch_off_is_as_before_round_b` (RB:1328) turned red on every fault, but they also do so when only a comment changes: they compare text. So I count behaviour tests only.

| Fault | Behaviour tests |
|---|---|
| F1: an old pin that is there but unreadable is accepted | **caught**, RB:899 |
| F2: a system error on the old pin (a link to itself) is accepted | not caught |
| F3: a short run writes a fresh note over the failed window | **caught**, 10 cases, RB:930 |
| F4: "another start" is answered although the used-up search is still the selected one | not caught |
| F5: a window settled at any step sets the count to 0 | **caught**, RB:1018 |
| F6: only the operator's own version is known, not those between | not caught |

**3 of 6 caught by behaviour; all 6 by the text comparison.** F6 was weaker than the error that was corrected, so I also planted that error itself (look back one search only): **caught**, RB:1031 with two and three searches. That makes 4 of 7. The tests are real for what was wrong; F2, F4 and F6 are side branches. F4 matters most: with it, an opener that refuses for any reason would end quietly.

## 5. Row B129: which open points matter once the switch is on

By reading, unless said otherwise. No work was done on them.

| Point | Lose a search? | Stop the loop? | Start without end? | Lines |
|---|---|---|---|---|
| (4) Step 3 trigger, shared files | It can close a good search: a program that writes `survivors_with_scores.json` between Step 3 and the count makes seeds look unscored. The walk-forward gate's rebuild also writes it in the root | Only after three such cases | No, the cap holds | W:1403; `agents/walk_forward_gate_apply.py:1186`. I did not check whether the two can overlap |
| (11) The recorded red tests | No | **Yes, two forms.** (a) Every trial of a Step 1 is pruned: no credit, a non-zero exit, a halt. The shipped setting is 3 trials with pruning on, and a trial with no forward survivors is pruned, so a poor window is just the case. (b) GAP 1, by run | No | (a) `window_optimizer_integration_final.py:2930`, `:4673`; `utils/step1_search_ledger.py:1186`; `agent_manifests/window_optimizer.json:261-264`; W:4957. (b) W:5024 |
| (15) A step that ran counts as nothing done | No | No | No. An approved request can run a step twice; it needs a result file that no known program writes | W:5360 |
| (16) Three faults without a test | No | No | No. The code has none of these faults | - |
| (17) A request used up though no step ran | No. A good window that was not judged can be noted as failed, which costs one more halt | Yes, for that request: it is archived as failed, and somebody has to ask again | No | W:5354, W:5041 |

**(11)(a) is the one that can come up in an ordinary week.** I did not measure how often all trials of a window are pruned. I did not match the other recorded red tests one by one.

## What I ran

| Run | Result |
|---|---|
| RB, whole file | 232 passed, peak 0.21 GB |
| 25 probes of my own, new text | 25 passed. Nine of them only print what happened; I read those by hand |
| The same probes, old text | 14 passed, 11 failed. 10 are the old errors; 1 is my probe itself, which needs a function the old text does not have |
| RB with six faults | Section 4 |
| RB without the 40 text cases, old error of point 5 | 2 failed, 190 passed |

- **Fixed paths.** `/home/michael/distributed_prng_analysis` is not in RB, `tests/test_watcher_b109_loopback.py` or `tests/test_watcher_b109_round_a.py`. The rig changes into the test's own folder (`test_watcher_b109_loopback.py:66`), and pointer and dataset are made there (`release()`, RB:788). My search of the two helper files went out in the same batch as the first RB run, not before it.
- **My mistakes.** One run of the old-text probes did not start (wrong Python) and was repeated. My probe for GAP 1 only prints, so its "passed" says nothing.
- No command was refused. Nothing was killed for memory. One test process at a time; the probes start and wait for their own children.

**Not run:** every other suite in `READY_l179a.md`, `test_discovery_boundary`, `test_watcher_halt_persistence`, `test_watcher_rig_power_m47`; any real step, training, GPU or fleet. The table in section 5 rests on reading, except GAP 1.

## Limits

- Steps, datasets, texts and databases were stand-ins. How often these races happen on the real machine was not measured.
- Outside the difference I read only what the questions needed.
- **Nothing here measures hit rate.** TFM is judged only by whether its pools hit more often than k/1000 on draws the sieve never saw.

READ 43 AND 35: BREAK 0, GAP 2, NIT 2; five points closed 5 of 5; planted faults caught 3 of 6; ready to land yes; open points of B129 that matter once it is on: (11), then (4) and (17)
