## Prior record

- **Searches** (worktree at `b749211`): `grep -lE -- TERM` for `time_order_key`, `combined.index`, `evening before midday`, `B235`, `B203`, `X-E2E-GRADE_R1`, `l223a` over `docs/PROJECT_FILE_CATALOG.md`, `TB_RULING_*`, `TB_RULING_REQUEST_*`, `PROPOSAL_*`, `CHAPTER_*`, `*_AUDIT.md`, `TODO_CONSOLIDATED.md`, `BACKLOG.md`, `LEADS.md`, `DAILY3_CONSUMER_CONTRACT_v1.md`, and `grep -rlE` over `docs/exchange`. Readers: `git grep` for both program names, `retrain_check` and `_orderings`, outside `docs`.
- **ALREADY RECORDED:** the fault and this correction (`s894a/PAGE_s894a.md`; it stands in `s896a/ATTACK_s896a.md`, claims 23, 24, 29); evening stored before midday (`docs/DAILY3_CONSUMER_CONTRACT_v1.md` 4.1); item 26's own correction (row B235); the gate's first real test waits (row B203).
- **NEW:** three test stand-ins that copied the old naming (below); a stricter reading of "edge inside a date" would stop item 26 in practice runs (below).
- **CHANGES A RULING:** none. Beta `X-E2E-GRADE_R1`:65 asks for the "original zero-based combined record index"; the vote keeps its number, the draw it is counted for changes. Beta should be told so.
- **Not searched:** the hosts, SER8, the private repository, `logs/`, git history, every real dataset, pointer, draw and ledger file.

# READY s899a: each vote is counted against its own draw

Base: b749211e55621721d12fa5fff93f4a68a6fbefbb
Proof and scratch folder: `~/s899a_scratch` on the Kamrui, removed. Input sums: OK (exit 0). Nothing was blocked or refused.

**What TFM can do now:** a walk-forward vote is counted against the draw it was made for, whatever order the file stores a date in. This measures no hit rate.

| File | Change | Lines in / out |
|---|---|---|
| `scripts/diagnostics/e2e_vote_harness.py` | names, and the draws with them, in time order after loading; edge check; help text | 11 / 2 |
| `scripts/diagnostics/e2e_grader.py` | the same for the rows; edge check for the graded and the control block; finds `pool_contract.py` also from a pinned copy under `data/`; format text | 13 / 2 |
| `agents/retrain_check.py` | expects the name at place t in time | 3 / 3 |

27 lines in, not 18: comments, the help text and the import path. The draw file is never written.

**Made-up draws, main against the change** (votes counted against another draw):

| Case | Main | With the change |
|---|---|---|
| 1 evening first | 80 of 80 | 0 of 80 |
| 2 midday first | 0 of 80 (was right) | 0 of 80; also 0 of 78 with edges inside a date |
| 3 mixed | 40 of 80 | 0 of 80 |
| 4 last date midday only | 80 of 81 | 0 of 81 |
| 5 edge inside a date | accepted | refused by both programs, nothing written |

**One choice to know about.** An edge inside a date is refused when a later draw of that date stands before it in the file. In a file stored midday first the cut is clean and is allowed. Refusing it too would stop item 26 and the console's rankings in practice runs, where played draws are added in time order.

**Old and new records.** No new field. The harness's `run_record.json` holds `harness_sha256` (old `3f2574f924ad`), the grader's `summary.json` holds `grader_sha256` (old `3ab8ce2a5330`), and `config_id` includes the harness's sum. Tried: the new grader refuses an old evening-first pool file as "stale target" (`logs/old_record_new_grader.txt`). On dates stored midday first, old and new names are the same and both right.

**Readers**

| Reader | Effect |
|---|---|
| `e2e_walk_forward.py` (driver) | code unchanged; its hits, ranks and `prev_block_*` choice now rest on the right draw. A `--range-end` row number or `--block-cut index` that splits an evening-first date now stops. Run commands need the new sums |
| `agents/walk_forward_gate.py`, its config and `walk_forward_gate_stats.py` | unchanged; no sum pinned there; it already refuses a split date |
| Item 26 (`_orderings`) | same votes for the same draws as before; only the name check moved |
| `utils/step1_screen.py` | uses the grader's arithmetic only: unchanged. Its own join by row stays wrong and stays off; its settings need the new grader sum |
| Console import (`import_practice.py`) | the vote's name now equals the sealed one on evening-first dates too, where it said "not recorded" |
| `compare_settings.py`, `e2e_miss_report.py`, `attribution_cycle.py`, `why_report_runner.py`, `e2e_vote_npz.py` | unchanged; they take the grader's rows, now right |
| `run_practice_loop.py`, `watcher_dispatch.py`, `watcher_trigger_approval.py` | reach it only through item 26: unchanged |
| `pool_contract.py`, `prediction_generator.py`, `proof_select.py` | name the programs in text or a list: unchanged |

**Tests changed**
- `tests/test_e2e_grader.py`: the five cases added.
- `tests/test_e2e_vote_ordering.py`, `tests/test_step1_screen.py`: the pinned grader sum, reason beside it.
- Three stand-ins named vote t by file row, so the corrected programs refused them. One line each, no assertion touched: `tests/test_retrain_histories.py:1204` (89 red, then 257 green) and `tests/fixtures/wf_gate/u2/fake_wf.py` (3 red in `test_walk_forward_gate_core.py`, then 28 green); `tests/fixtures/wf_gate/attack/attack_wf.py` had the same line and was changed with it.

**Test files run:** 33, one at a time, on main and with the change; highest peak 0.7 GB. With the change 1003 green and 81 red. **The same 81 are red on main; none is new.**
- 73 need a git checkout, which a `git archive` tree is not: `test_practice_loop_item54.py` 62, `test_registry_ll_register.py` 9, `test_e2e_grader.py` (`test_cli_subprocess`) 1, `test_step1_screen.py` (`G-DEFAULT-OBJ`) 1.
- 8 are in the old attack files `attack2_item7/test_io_apply.py` 1, `attack_s304a` 4 + 1, `attack_s307a` 2; the messages I read are about the gate's block length and geometry. I did not trace each one.

**Item 16** (`516eeaa87089`): both orders apply and give the same tree; the five cases are green on it.

**Owed, on a git checkout before landing**
- The 73 above; the practice-loop file matters most, because item 26 runs there.
- Not run because they train a model, if only a small one: `test_e2e_vote_harness`, `test_e2e_vote_ordering` (so its new sum is checked by comparison only), `test_1b_step6_nn_refusal`, `test_grading_code_gates`, `test_hash_policy_b1_b6`, `test_step6_open_items_h2_s5_a6`, `test_selfplay_nn`, `test_why_report_runner`, `test_walk_forward_gate_e2e`, `e2e_wf_retrain_selftest.py`.
- Forbidden by the brief and touching a changed path: `test_grading_link`, `test_e2e_vote_ll5`, `e2e_walk_forward_selftest.py`; `test_loop_entry_replay` through `loop_harness.py`. `test_loop_wiring` uses the same helper, which builds the training fixture: not run either.
- Not run because they name real paths: `attack2_item7/test_res_leak.py` (real draw file), `test_switch_check.py` (main tree), `test_walk_forward_gate_owner_s104a.py` (the gate's real state folder).
- `tests/mutate_e2e_grader.py`: not run; all its grader anchors are still found once.
- An independent attack and Beta's read.

**Limit:** the grader's sum no longer covers all its code: the order rule is in `pool_contract.py`. A counted run records the commit, which covers it; a `--no-provenance` run does not.

CORRECTION 1: program lines 27 in, 7 out, files 3; five cases red before 4 (case 2 was already right), green after 5; wrong pairs after 0/321 (0/399 with case 2's second block); other tests green 998, red 81 (each red on main too: 73 no git checkout, 8 old attack files); applies with item 16 both ways yes; owed: the 73, 11 files that train (test_loop_wiring among them), 4 forbidden, 3 with real paths, mutate_e2e_grader; package sum a98f6b66201a
