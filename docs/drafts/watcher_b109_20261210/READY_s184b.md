# READY s184b: B109 loop-back, fix round 1 (2026-12-10, base dcbd478)

## Prior record

**Searches run**
- `ATTACK_s182a.md` and `READY_s180c.md` (this folder), `attack_s182a.py`
- `grep -nE '^\| B109 ' docs/TODO_CONSOLIDATED.md`
- `grep -rnE "opened only|only by the operator|explicitly, by"` in `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md`, the search ledger, `agents/watcher_agent.py` and the to-do list; sections 2.5 and row 12 of that proposal
- `/bin/grep -rnlE "watcher_loopback|OPEN_REASONS|loopback_to_step1" docs --include=*.md`: only `READY_s180c.md`
- `grep -rn OPEN_REASONS --include=*.py .`: no existing test pins the tuple
- The main tree's `logs/e2e_session/`, read only

| Item | Label | Record |
|---|---|---|
| WATCHER may open a Step 1 search with nobody present | CHANGES A RULING, owner has ruled | `OWNER_RULING_four_track_lanes_20261209.txt:18` (2026-12-10 07:47) changes proposal v1.1 section 2.5 |
| Fix 1, stop during the failing step | ALREADY RECORDED | `ATTACK_s182a.md` BREAK 1 |
| Fix 2, a restart resets N | ALREADY RECORDED | `ATTACK_s182a.md` BREAK 3 |
| A run that ended normally ends its count | NEW | my reading of "durable for the run"; see Questions |

**Not searched:** the host, ser8, the private repository, the catalog, `docs/BACKLOG.md`, `docs/LEADS.md`, chapters, audits and `docs/exchange/` (s180c's search covered these for B109).

## State

Both fixes are built and tested, and the companion diff is applied. The switch stays **off**. Nothing was committed or launched, and no GPU or rig was used.

## Fix 1: a stop leaves the search alone

- WATCHER checks for a stop with the same two conditions the pipeline loop uses: `check_safety()` (halt file, kill switch) and `_pipeline_running` (cleared by SIGTERM).
- It checks when a window fails, and again just before the close.
- When stopped, it closes nothing, opens nothing and launches nothing. It writes one `loopback_skipped_stop` line to `watcher_decisions.jsonl` with the reason. The operator's halt text is kept.
- **Remaining gap:** a stop that lands between the close and the open, two adjacent ledger calls, still ends with the new search open. Nothing launches.

## Fix 2: the count survives a restart

- No count is kept in memory. Before each loop-back WATCHER reads it from `watcher_decisions.jsonl`.
- Each `loopback_to_step1` line now holds `loopbacks_used` and `record_sha256` (hash of the record). The record also names the log file it read and that file's sha256 (`count_file`).
- If a line is missing (killed before writing it) or its hash is wrong (edited), WATCHER counts the searches it opened in the append-only search ledger instead.
- After N, every restart escalates at the next failing window. Clearing the halt does not give more loop-backs. A search opened by the operator starts a new count.
- A run that ends normally writes `loopback_run_passed`, and the next run starts at 0. A window skipped because of a stop does not count as a pass.

## Changed lines

`agents/watcher_agent.py`: 328 lines added against main (257 in s180c), none removed or edited. **Owner applies by hand:** `watcher_agent_s184b.diff` in this folder is the complete change against dcbd478 and replaces the s180c diff.

| Lines (new file) | Content | This round |
|---|---|---|
| 988-1189 | settings, own-survivor count, close and open | added 1009-1012, 1020-1058, 1166 |
| 1464 | `__init__` | no |
| 2817 | `run_step` remembers the search | no |
| 3716-3813 | trigger and loop-back | added or edited 3717-3727, 3756, 3761-3768, 3780-3790, 3796-3802 |
| 3893-3897 | `run_pipeline` reads the switch | edited 3896 |
| 3925-3932 | generation before Step 1 | no |
| 3976-3984 | the hook | no |
| 4117-4120 | end-of-run record | added |

- `utils/step1_search_ledger.py:69`: `"watcher_loopback"` added to `OPEN_REASONS`, nothing else.
- `watcher_policies.json`: as in s180c.
- `tests/test_watcher_b109_loopback.py`: 9 new gates, 11 new mutants and a test that pins `OPEN_REASONS`. The loop-back tests now use the real tuple, not a patched one.

## Tests

**New gates.** Before the fix 8 of the 9 were red (`logs/s184b/red_first.log`). The ninth (a passed run ends the count) was already green, because the old count lived in memory. After the fix: 57 passed. All 11 new mutants are red on the intended assertion.

**Attack file, unmodified:** 61 passed, 6 failed (was 58 and 9).
- The stop tests (2) and the restart test now pass.
- Switch-off comparison: all 40 cases equal main, and both controls behave.
- The 6 still red are listed under Open.

**Named suites:**

| Suites | Result |
|---|---|
| 9 `test_watcher_*.py` | all pass |
| 11 others that import the search ledger | 8 pass, 3 red |

- The 3 reds are `test_pwc_backup_stage3`, `test_seed_domain_cursor_amendment` and `test_s172_miner_seed_start`. They fail at the same gates in a clean clone of dcbd478, so this change did not cause them.
- `test_step0_switches_item6c` was red side by side (its clean-folder check saw files from the other suites) and passed when run alone.

**Limits:** child processes, fleet checks and dataset checks are stubbed. The second WATCHER was a second instance in the same process, not a separate one. SIGTERM was simulated by clearing the flag its handler clears. Nothing here measures hit rate.

## Open, not changed

Left out of this round by the brief:
1. The Step 3 trigger cannot fire with the real Step 3 script, and its count charges earlier runs' rows.
2. No hashes on passing counts or on the Step 5 loop-back's evidence.
3. A Step 1 where no trial completes halts.

Also open:

4. With an unparseable `watcher_policies.json` the build logs one ERROR line that main does not. This is the only known difference from main with the switch off.
5. WATCHER accepts an old scored file if Step 3 exits 0 without writing. The real Step 3 script deletes the old file first (attack report, section b).
6. If WATCHER dies between the close and the open, no search is open. The next Step 1 stops cleanly, with no escalation, until someone opens a search.
7. After a loop-back, restarting with the original pinned command is refused (`STEP1_SEARCH_MISMATCH`) and halts. The restart must be unpinned. If `window_trials` is set in the policy, the restart must use the same value. By reading, not run.
8. Outdated wording: `agents/watcher_agent.py:2736` still tells the user "A search is opened only by the operator". I left it because changing it alters switch-off output. Proposal v1.1 section 2.5 needs a line naming the 07:47 ruling.

## Questions for the owner

1. Should a run that ends normally reset the count? I built yes. If the count never reset, WATCHER would stop looping back after N in total until a person opened a new search.
2. What is N? 3 is still a placeholder.
3. Proposal v1.1 row 12 cites the S176/S179 rulings: reruns become autonomous only after a walk-forward baseline. Does the 07:47 ruling replace that too? It matters before the switch is turned on.

## File hashes (sha256)

- `agents/watcher_agent.py` `e49bfb4cc4c9541cbf5166de6320f2fd6ed3ed6a5ef5d8076923999b2ebf22b9`
- `utils/step1_search_ledger.py` `61ad226109f4b6d1f104980620a782ce751be55200d609958d540bdbb4199e93`
- `watcher_policies.json` `08dfc12bfa52fc2ecbe589926b955d8062f2ec16eaaa8098a8d7e397a28aac6c`
- `tests/test_watcher_b109_loopback.py` `a2d4066bf52c4b0fad8ec818764a837f14c9b3f6ef1eaad9cfee01328ff51f22`
- `watcher_agent_s184b.diff` `2306c28696f8432d2552fdc1f072fcf5a3e6e3c5b50f7434627bb7fb59e53b2d`
- `logs/s184b/` (git-ignored): `red_first.log` `551727cafd911ad3157e4048ca3fa2856873f1bef0b2fcc1cb0a9f23597e9c7f`, `b109.log` `05357fddaa064b7478c4ca7b28bd5761a734568de5e1170ac47904d7bf6f5385`, `attack.log` `476135e70f4cea9da8e4ae704ae161edbb0418b477e6da3e208dc057b677f8cf`, `suites.txt` `e466041df1e697232d34f9bdda2ff56740e092264ea97ecc9a0fc34dd7db526f`
