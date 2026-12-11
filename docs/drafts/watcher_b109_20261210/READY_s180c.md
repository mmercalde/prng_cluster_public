# READY s180c: B109 loop-back in WATCHER (2026-12-10, base dcbd478)

## Prior record

**Searches run**
- `grep -n '^| B109 '` and `'^| B94 ' docs/TODO_CONSOLIDATED.md`
- `grep -nE "B109|loop-back|loopback|loop back" -r docs/PROJECT_FILE_CATALOG.md docs/BACKLOG.md docs/LEADS.md docs/CHAPTER_* docs/PROPOSAL_* docs/TB_RULING* docs/*_AUDIT.md docs/exchange docs/TODO_CONSOLIDATED.md` (output cut at 50 lines)
- `grep -rl step1_search docs --include=*.md`; `grep -n "opened_reason|only by the operator|regime" docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md`
- Owner rulings in the main tree's `logs/e2e_session/` (read only): `OWNER_RULING_lead_list_20261208.txt`, `..._owner_questions_batch2_20261207.txt`, `..._run3_decisions_b109_high_20261207.txt`
- `docs/drafts/run3_v1/RUN3_SERIES_RESULT_20261208.md` sections 3-6

| Item | Label | Record |
|---|---|---|
| Too few survivors at Step 1 or 3 returns to Step 1, pins off, N times, then escalate | ALREADY RECORDED | B109 |
| Count the run's OWN survivors | ALREADY RECORDED | `OWNER_RULING_lead_list_20261208.txt`, item 1 |
| All Step 5 families failed = the same loop-back | ALREADY RECORDED | B94 Q4, owner 2026-12-07 19:44 |
| **WATCHER itself closes and opens a Step 1 search** | **CHANGES A RULING** | `PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md` §2.5: a search is opened only explicitly, by the operator's CLI (the Chapter 13 route is not enabled). B109 cannot work without this. **Needs the owner's word** |
| Exit code 3 for "every family failed" | NEW | assumption, see below |

**Not searched:** the host, ser8, the private repository, `docs/TFM_SESSION_HANDOFF_*`, and the S179/S176 ruling texts (read only as v1.1 cites them).

## State

Built and tested, switch off. **Turning the switch on today halts at the first failing window instead of looping**, until the one-word companion change below lands.

## What changed

`agents/watcher_agent.py`: 257 lines added, none removed or edited. Owner applies by hand.

| Lines (new file) | Content |
|---|---|
| 988-1145 | settings reader, own-survivor count, close/open of the search |
| 1420 | `__init__`: `_step1_search_id = None` |
| 2773 | `run_step`: remembers the search this Step 1 ran |
| 3672-3745 | `_loopback_trigger`, `_try_loopback` |
| 3826-3830 | `run_pipeline`: reads the switch once |
| 3858-3865 | `run_pipeline`: notes the current generation before Step 1 |
| 3909-3917 | `run_pipeline`: the hook, after `evaluate_results` |

- `watcher_policies.json`: new section `step1_loopback`.
- `tests/test_watcher_b109_loopback.py`: new.
- `agents/watcher_loop.py`: not changed. Its v1 step list is 3, 5 and 6 (`V1_ALLOWED_STEPS`), so it has no Step 1 to return to.

**Companion change, not applied (outside my file scope):** `COMPANION_open_reasons.diff` adds `"watcher_loopback"` to `OPEN_REASONS` in `utils/step1_search_ledger.py:69`. I did not label these searches `"operator"`: the append-only search record would then say the operator opened them. Without the change WATCHER closes nothing and escalates, naming the missing reason.

## Switch

`watcher_policies.json` -> `step1_loopback.mode`, default **`"off"`**, same style as `why_report_auto`. Off, absent, or a bad value (logged at ERROR) = today's behaviour.

| Setting | Shipped | Meaning |
|---|---|---|
| `max_loopbacks` | 3 | N, per pipeline run. **My placeholder: the owner has not given N** |
| `min_own_survivors` | null | null = the existing 50 for `survivors_with_scores*.json` |
| `window_trials` | null | null = the run's own trial count |
| `step5_all_families_failed_exit_code` | 3 | 1 and 2 are refused as values |

## Behaviour when on

- **Own survivors, Step 1:** `l2_winner_count` in the published generation's `provenance.json`: the distinct seeds this run's sieve kept, before the merge. The generation must be the direct child of the one current before this Step 1, and its sha256 must match its directory name. Otherwise WATCHER escalates.
- **Step 3:** the same number, less this run's seeds that have no scored row.
- **Too few:** the failed search is closed. A new one opens with no pins, from this run's first seed to the end of the old range, with `repeat_of` = the failed search. The run returns to Step 1 with a fresh study.
- **N used, or anything refuses:** escalate and halt, as today.
- **Record:** one `loopback_to_step1` line in `watcher_decisions.jsonl` with step, own count, minimum, cumulative rows, attempt, both search ids, and the sha256 of every file read for the decision (policy file included). Refusals are `loopback_refused`. A Telegram text is sent for each loop-back.

## Step 5 exit contract assumed

**Exit code 3 exactly, and only when every model family failed.** Codes 1 (refusal or crash) and 2 (degenerate target, argparse) halt as today. On main, Step 5 still exits 0 in that case (row B94), and I found no new exit code in the s166b B94 build. So this trigger stays silent until Step 5 is changed.

## Tests

| Suite | This change | Base dcbd478 |
|---|---|---|
| `test_watcher_b109_loopback.py` | 37 passed (11 gates, 23 mutants red, 3 checks) | new |
| `applied_record` / `dispatch_nollm_notify` / `fixes_r14_r15_r17_b21` | 44 / 35 / 33 | same |
| `llm_integration` / `retries_zero_r18` | 13 / 32 | same |
| `followup_repairs` / `safety_repairs` / `loop_lane_a` (run as scripts) | 17/17, 21/21, 30/30 | same |

- The new tests use the real pipeline loop, `run_step`, evaluation and search ledger in a temporary folder. The child processes, fleet checks and dataset checks are stubbed, and the companion reason is patched in.
- The generation reader was also run read-only on the main tree's current generation (hashes matched, own 0 of 0 rows).
- **Not run:** a real Step 1, any GPU or rig, a real credited chunk followed by a loop-back, the `step2_apply on` route.
- Logs: `logs/s180c/` (git-ignored).

## Limits

- A Step 1 that exits non-zero still halts, including "no credit" when no trial completed (for example all pruned). That is a step failure, not a count.
- Only runs whose own range includes Step 1 can loop back. A run started at Step 2 or later (including an approved Steps 3-6 request) behaves as today: it has no survivors of its own, and its approval does not cover Step 1.
- The loop-back count is per run. A restart starts again at 0.
- If WATCHER dies between the close and the open, no search is open and the next Step 1 stops cleanly. The close reason names B109.
- Already so before this change: `watcher_history.json` gets no entry for steps graded by file, so loop-backs are in `watcher_decisions.jsonl` only.

## Questions for the lead

1. **Owner:** may WATCHER close and open Step 1 searches when this switch is on? If yes, land the companion diff with it.
2. **Owner:** what is N?
3. **Trials in the new search.** A run pinned to one trial would search again with one unpinned trial. I suggest setting `window_trials` before turning the switch on.
4. **Range.** I start the new search at the failing run's first seed, so chunks that already passed are not swept again. The alternative is the whole old range.
5. **"Own new".** I count every distinct seed this run kept, even one already in the cumulative file. Counting only never-seen seeds would be `final_row_count - prior_row_count`.
6. Each loop-back starts a full GPU Step 1 with none of the runbook's manual between-run checks (volume gate, rig checks). Is that acceptable unattended?
7. Does B94 adopt exit code 3?

Beta reviews before commit (row B109).

## File hashes (sha256)

- `agents/watcher_agent.py` `47be70e4138ec3036d35ac787269c4bf510277d257b24ab9edc3063a147d122a`
- `watcher_policies.json` `08dfc12bfa52fc2ecbe589926b955d8062f2ec16eaaa8098a8d7e397a28aac6c`
- `tests/test_watcher_b109_loopback.py` `8ca2d452215b61f5baa3a959e7a02891d26510668c13e82483501df623cbed15`
- `COMPANION_open_reasons.diff` `ff6b256a5c7621962862891e88a66515ee2a2cf941ddcdd806f45b7f250d83fd`
