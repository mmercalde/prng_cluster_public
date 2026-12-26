# READY: every finished practice cycle explains its own model

Base: c6ed5ce6d3f01c82d09567149e9184a0e82b9dd1 (the console's first landing is in it), with the console's one set (`console_practice_view_landing_set_l216a`), 26, the join and 27 landed before it. It also fits behind the whole row (26, the join, 27, 19, 4, 43 + 35, 8, M2, 24). The package itself gives the same bytes with or without the console's set; the to-do edit stops until that set has landed.
Proof and scratch folders: none left from s870a (`/tmp/s870a`), s875a (`/tmp/s875a.nhxR`) and s877a (`/tmp/s877a_scratch`), all removed. The proof on SER8 that ended at 9:48 PM is the lead's; its folder is not known here.

**The one correction (s875a):** the proof on SER8 showed `tests/test_ll8_attribution_cycle.py` red, because its gate of 11-28 lets no tracked program import `attribution_cycle` in its own process and `scripts/diagnostics/loop_attribution.py` does so on purpose; the correction (l219a's `ll8_one_line.diff`, in the package) allows exactly that one file by its path, and an import of `attribution_cycle` or `loop_attribution` in any other tracked `.py` file stays red. No program line changed.

The text below is s870a's, brought up to date where the base, the file count and the test are named, and by s877a where it speaks of the console, whose set lands first.

## Prior record

- **s877a's searches and labels, and what it carries over from s875a's report:** `REPORT_s877a.md`. **s870a's searches** on `7ebac33`: `grep -n -i 'attribution|P0-C'` and row B8 in `docs/TODO_CONSOLIDATED.md`; `git ls-files | grep -i item16`; `grep -rl l199a docs`; `grep -rn 'correct model loader' docs`. The search over catalog, rulings, proposals, chapters, audits, backlog, leads and exchange is l204a's (`records/READY_l204a.md`); I did not repeat it.
- **Labels.** The package, its read and its limits: ALREADY RECORDED (`records/`). The owner's yes and conditions: ALREADY RECORDED (`docs/exchange/from_beta/CHAT_BETA_MESSAGES_20261224.md:1165-1171`; in short in the to-do, section 0). The landing form and the to-do edit: NEW. CHANGES A RULING: none.
- **Not searched:** the ruling files (`logs/`), the hosts, VM101, SER8, the private repository, item 16's package (not in the inputs).

## What TFM can do with it

After every practice cycle that sealed a pool, the loop starts a separate program. It leaves in `loop_runs/<cycle>/attribution/` each survivor's seed, rank and signed share of each feature, and the checksum of the model that made the pool. Until now nothing in the loop did this.

**On in practice workspaces** from the first one set up from a commit that holds this package (`watcher_policies.json`, `loop_attribution`, `mode: practice`). A workspace that exists keeps its own older copy.
**No way to real draws:** `_explain` returns at `agents/watcher_loop.py:2021` when there is no practice request, before it reads the setting; `start()` refuses such a request in a workspace without the practice marker (`:1603`).

## The owner's six conditions (2026-12-25, 6:20 PM)

R = `scripts/diagnostics/loop_attribution.py`, L = `agents/watcher_loop.py`, T = `tests/test_loop_attribution.py`.

| Condition | Where | Shown by |
|---|---|---|
| 1. Reuse the existing attribution | R:46, `run_attribution_cycle` (LL-8); its file is not in the package | T run "on" |
| 2. Signed contributions, survivor identity, model identity | R:104-106, `:113` | T:84-88; `probe_truth.py` (l204a) |
| 3. Correct loader, feature order, normalization | R:75-80: the one inference bundle, then its ranking against the sealed one | T:84 with a normalized net; `probe_truth.py`: shares recomputed, largest difference 0.000000003 |
| 4. Records kept across retrains | R:126: each cycle its own folder, moved in whole; a second start cannot replace it | T:75-92, three cycles; the change of model only with a stand-in (l202a), not a real retrain |
| 5. Open to the Observation Console | R:111-116: finished files with their checksums | **met:** the console's import reads them and `/training` shows them, since `17eb8a5` (its set l216a); tested there on made-up records |
| 6. It only watches | L:2018-2036: any fault is one log line | T:134-139: pools, grades, decisions, steps and files equal in the runs on, off, failing, too slow |

**What the console shows of it,** since its set l216a (`17eb8a5`, row B111): on `/training`, for a chosen draw of a practice run, the model that made the pool, each survivor's rank, seed and largest signed shares, all inputs in order, and hits against misses. A cycle without such a record is named with the reason. The records come in with one import and one copy by hand; the page does not follow the running program. A run set up before this landing shows "not recorded".

## Limits

| Limit | Line |
|---|---|
| The sidecar has no checksum check of its own any more (given up by l204a); the ranking must still equal the sealed one | R:75, `:79` |
| No test plants a difference between rebuilt and sealed votes or ranking; only the equal case is tried | R:72, `:80` |
| Change `mode` only when no retrain request waits: any edit of the settings file closes it (`POLICY_CHANGED`) | `agents/watcher_trigger_approval.py:897`, `:1136` (l202a, NIT 1) |
| All reports of a workspace share one work folder; after a killed loop one of two can lose its record | R:23, `:122` |
| A report that was cut off is not made later; a STOP can be noticed up to 120 s later | L:2028 |
| Rounding differences up to 0.00001 of the largest score are allowed; the sealed order is the one recorded | R:79 |
| Tried on made-up data and a neural net only; no tree model, card, real Step 6, or cycle that abstained | `records/` |

**A smaller choice, not applied: `cut18.diff`** takes out 23 lines (program 109 instead of 132, package 136 instead of 159). It costs LL-8's comparison of hits with misses, the only part that uses the grades, and the check of the rebuilt votes. l204a recommends against it, and so do I. It fits on top without a shift; the lists must then be made anew.

## Landing

20 paths (`landing_paths.txt`): s870a's 18, the test and `REPORT_s877a.md` (in the place of s875a's). By force: none (`watcher_policies.json` is ignored by name, `.gitignore:41`, but tracked; a plain `git add` takes it). By the owner's hand: none (`scripts/owner_land.py:86-87`, `scripts/gate12_parity_gate.py:174-185`): the ordinary way.
1. `git apply --check -v --whitespace=error-all package_attribution_land.diff`, then `git apply`: no shift may show.
2. `python3 -I todo_edit_attribution.py docs/TODO_CONSOLIDATED.md <new file> --prev <landing before> --console <landing of the console's set> --date <YYYY-MM-DD> --final`; put the new file in place. It stops when row B111 does not name the console's set, or names another hash. Put the same hash for `17eb8a5` in this READY (twice above, once here), then make its sum anew in `landing_list.txt` and `SHA256SUMS`.
3. Item 16 changes `agents/watcher_loop.py` too. **The fit with its new round has not been tried** (`REPORT_s870a.md`).

**Tests** on the tree behind 27: attribution 1, b140 38, item 54 65, Lane A 40 of 40, retrain-swap `-k recipe` 4, all green (s870a, `PROOF_LIST_attribution.md`). LL-8's gate alone (s875a): green, and red with each of three planted imports. **Owed on SER8: the whole of `tests/test_ll8_attribution_cycle.py`;** it trains models and was not run here.

Nothing here measures hit rate. TFM is judged only by whether its pools hit more often than k/1000 on draws the sieve never saw.
