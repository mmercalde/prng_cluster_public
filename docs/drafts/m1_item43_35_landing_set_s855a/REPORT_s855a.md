# REPORT s855a: the landing set of items 43 and 35

## Prior record

Searches, labels and what was not searched: `READY_i43_35_land.md`, "Prior record". First command: `534cc49`, as ordered. `SHA256SUMS_lead`: all match. Main `56a15b1` was rebuilt from the diff; its to-do list equals `TODO_56a15b1.md`. **No test was run, and no command was refused.**

## Open: what the lead must do or decide

1. **Item 27 does not apply behind the join.** Three places clash; all other parts only move. My proposal is `for_lead/proposal_4_i27_behind_join.diff`, the whole of item 27 refitted. Neither package was changed, and nobody has tested or read the result.

   | `4_i27` against `3_join` | Proposal |
   |---|---|
   | `agents/watcher_loop.py`, text at the top (27: `@@ -7,12`; join: `@@ -12,6`) | Item 27's two sentences and the join's "AMENDED by the owner" both stay |
   | `agents/watcher_loop.py`, `decide()` (27: `@@ -1247,15`; join: its description) | Item 27's code; the join's sentence on `_watcher_retrain` goes into the new description |
   | `tests/test_b140_loop_staged_name.py`, `test_7_every_site_is_listed` (27 and join: `@@ -860`) | The expected list holds both additions: `… + [the three retrain names] + RECORD_REFUSED`, compared sorted |

   Compared as text, the lists in that test match the joined program.
2. **The owner's words for row B175 are missing.** His ruling of 12-19 keeps the child's fresh read of the pointer; the package drops it. The request quotes his direction of 12-24, 6:10 PM, but that does not speak of this point. The to-do edit leaves the mark `@OWNER_WORDS_B175@` and refuses `--final` until it is filled.
3. **The refit is new and unproved.** It is small (READY, "The package on `56a15b1`"), but the suites have not run on it.
4. `@MAIN_FULL@` in the READY: the full sha of `56a15b1`.

## Row B129 (11)(a): true only on the older route

l184a's lines are right, but `agent_manifests/window_optimizer.json:275` ships `use_range_miner: true`, and that route leaves the function at `window_optimizer_integration_final.py:2741`, before the only prune (`:2930`).

| | Every trial without forward survivors | What WATCHER does |
|---|---|---|
| **Shipped, RANGE-MINER** | Every trial is complete, with 0 survivors. Step 1 gets its credit and passes | Counts 0 own survivors, below 50, and **opens the next search** |
| Persistent workers | Never pruned either (`:2797`) | The same |
| **Older route, both off** | Every trial is pruned, none is complete (`utils/step1_search_ledger.py:1186`), non-zero exit (`:4673`) | **Halts** (W:4957). After the clear, Step 1 runs the same seeds again |

So a Step 1 without survivors is already treated as it should be, except on the older route. All of this is by reading; one recorded run fits it (run 3 of run07: its trial added 0 rows, Step 1 published and nothing halted, `docs/drafts/run07_v1/RUN07_SERIES_RESULT_20261213.md:111-112`, `:201`; the switch was off).

**To treat both the same:** 0 lines for the shipped setting. For the older route 1 line, `enable_pruning` to `false` (`agent_manifests/window_optimizer.json:264`). It costs the time of the reverse sieve, and it is part of a search's identity, so a search that is already open would no longer match. Keeping the pruning needs about 15 to 20 lines in WATCHER (my estimate). Nothing was built.

## Also good to know

- The to-do edit adds **no new row**, so it does not compete for a number. Tried on `TODO_56a15b1.md`, behind item 26's edit, and behind 26, item 19's edit and four made-up rows. The edits of the join and of items 20 part b, 27 and 4 were not in my inputs.
- It also notes row B109, which still said "The switch stays off".
- `tests/test_watcher_rig_power_m47.py` is not on this main.
- Gemini's quota, the Kamrui and SER8 were not looked at.

SET 43 AND 35: package applies on 56a15b1 yes; behind the six others yes (but item 27 does not apply behind the join: `agents/watcher_loop.py` twice, `tests/test_b140_loop_staged_name.py` once; proposal given); paths 35, by hand 35 in one commit (1 of them, `agents/watcher_agent.py`, forces it); B129 (11)(a) true no with the shipped settings, yes on the older sieve route, lines to close it 0 shipped, 1 older route; open marks: `@MAIN_FULL@`, `@OWNER_WORDS_B175@`, `@DATE@`, `@HASH_PREV@`, `B=`, `TREE=`
