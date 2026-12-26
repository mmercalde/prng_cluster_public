# l205a: item 16's correction round, the one read

**Verdict: all five of Beta's faults are closed. BREAK 0, GAP 3, NIT 5. It can land.**
A second seal is still possible, but only when two records of one cycle are lost together (G1). Q6 is closed by the loop; the release program itself still does not refuse (G2).

Base: 7ebac33, then the stack (26, the join, 27), then `package_l199a.diff`. All applied cleanly; `SHA256SUMS_lead` gave no error.
L = `agents/watcher_loop.py`, D = `chapter_13_diagnostics.py`, O = `chapter_13_orchestrator.py`, P = `pool_contract.py`, S = `scripts/stage_release.py`, T = `tests/test_loop_real_cycle.py`.

## Prior record

Searches: `grep -rlE "predecessor_not_found|context_pinned|CHILD_STILL_RUNNING|_step6_never_sent|BACKLOG_CLOSED"` over the catalog, `TB_RULING_*` (requests included), `PROPOSAL_*`, `CHAPTER_*`, `*_AUDIT.md`, `TODO_CONSOLIDATED.md`, `BACKLOG.md`, `LEADS.md`, `docs/exchange`. One hit: the item 16 request to Beta (not opened). Read whole: Beta's review, `READY_l199a.md`, the delta.

| Item | Label |
|---|---|
| Q1, Q3, Q4, Q6, Q9 | ALREADY RECORDED (Beta's review) |
| G2, the release program | ALREADY RECORDED (Beta Q6; S:1286; READY limit 6) |
| G1, G3, N1 to N5 | NEW: not in Beta's review or in the READY |
| CHANGES A RULING | none |

Not searched: `logs/`, the hosts, SER8, the private repository, REV9, most of `docs/drafts/`.

## What TFM can do now that it could not do before

Once the switch is on, one failed look at a cycle record or at the ledger inside the grader no longer costs a second seal, a retrain request or a release. The draw stays out of the grade's log until its release. No release program left behind can publish after the first seal.

## 1. Beta's five, by my own runs

Probes: `probe_a.py` (Q1), `probe_b.py` (Q3, Q4), `probe_c.py` (Q6, Q9, one more Q4). Output: `out_probe_*.txt`.

**Q1: closed.** (L:2242, L:2266, L:2133, L:2715; test T:1671)
- One failed read of `pre_seal.json` or `decision.json`: one seal, no notice, the next look goes on. Two or three in a row: he is told once, still one seal.
- Either file lost or damaged, or both lost: one seal, handed on. Both damaged: refused and told.
- `context.json` moved out as told, then killed four times on the way back, and the file lost again after the release: same cycle, same decision `pending_approval`, same audit file and digest.
- One step further found G1 and G3.

**Q3: closed.** (P:2092, P:2520, D:319, D:338, L:2954, L:2983; test T:1727)
- Beta's three faults (ledger, lookup, hashing), one and two days: the decision is about the sealed midday, all draws have a line, released.
- The lookup failing for the whole first grade: graded once more, then the same good end; also after a kill right behind the second grade.
- Failing in both grades: the cycle stops and he is told.
- The ledger failing twice in a row inside one grade: damaged grades and four notices (the READY's limit 9).

**Q4: closed.** (O:1490, O:1503, O:1726; test T:1773)
- Log before the release: start lines and one line "finished". No draw, grade, hit or trigger; also after a killed grade and after two grades.
- Release record or staged pointer damaged: it still withholds.
- As the READY says (limit 11), the result file and three workspace files hold details before the release.

**Q6: closed for what Beta found.** (L:3079, L:3821, L:2891; test T:1799)
- Child standing still, loop dead, with one or two journal lines, or one failed read of the journal: every start is refused, no seal. After the child ended, the next look sealed normally.
- Only when that journal is taken away while the child still lives does Beta's fault come back.

**Q9: closed.** (L:3077, L:3111, L:1200; test T:1842)
- A config error before each of the six programs of a day: nothing left running, told once, the next look goes on.
- A child that cannot be ended: told; the next start is refused; it goes on when the child is gone.
- Beta's `notes-about-prediction_generator.py.txt` no longer refuses. Another program with the exact name `prediction_generator.py` as an argument still does, which is the careful side.

## 2. Q6, said plainly

Beta's fault was: "A surviving backlog child published a new candidate after the first seal with no grade references." The loop's side alone closes that. Beta also wrote "A parent-side check alone cannot close that interval." The round did more than a check: the child has a journal, and no loop starts while it lives, so no seal can come in the interval.

Beta's correction had a second half that is not built (G2). I ran the release program by hand with `--backlog` after a first seal: exit 0, released, `grade_refs` empty.

What would close it, in words:
- S:1286, in `authorise`: if `--backlog` is given, it is not the first release, and the ledger holds a sealed pool with its receipt, refuse with `BACKLOG_CLOSED`. `authorise` already runs a second time under the grade lock.
- S, `do_release`: take the ledger's lock behind the grade lock and hold it past `_replace_file`. Today the grade lock is let go right before the move.
- It touches the release program for real streams, one refusal text in the loop, and one test. `test_i6_a_later_release_takes_no_approval` has no seal, so by reading it stays green.

Tying the release to the checked version is not needed for the loop's route: see N5.

## 3. Nothing lost

- `test_loop_real_cycle.py` before the round has the exact digest Beta was given (`2c01cfe3...`). The round only adds to it: no line removed, five test functions (17 cases) added.
- `test_loop_real_mode.py`, `test_first_seal_u8.py`, `test_loop_entry_real.py`, `test_u5_grading_output.py` and `test_b183_ledger_header.py` still have the digests in Beta's table.
- `test_b140_loop_staged_name.py`: the round changes one number (7 to 8) and a comment.
- The two older packages of the refit table were not among my inputs, so I compared by digest and not package by package.
- Item 27's seal check: in practice and replay the new line does nothing (it asks for real mode first), by reading. In real mode it holds, except G1.

## 4. Too much?

Nothing that none of the five needs. The second try on the receipts file (P:2118) goes slightly past Beta's runs and does no harm.
Two effects do not depend on the switch: Chapter 13's sealed block gains `predecessor_not_found` when that file is missing, and the short log line applies to any staged pointer named `daily3_candidate.json`.

## 5. The five stated limits outside the round

Unchanged. `_scraper_config`, `_need_files`, `run_steps`, `_group_lives` and `pid_alive` are the same text before and after the round; the stop after a failed grader (L:2950) is not in the delta.

## Findings

| | Where | What the run shows | In an ordinary week | Smallest correction |
|---|---|---|---|---|
| **G1 GAP** | L:2245, L:2270 | `pre_seal.json` and `children.jsonl` of one cycle both lost beside a whole seal: **sealed twice**, `LOOP_NO_SEAL`. `_step6_never_sent` outweighs the seal in the ledger | Very unlikely: two files must be lost, and the loop must have died between seal and end record | Let a whole seal win: at L:2245 also ask that the class is not sealed; at L:2270 skip only while the draw to seal is unknown. Tried and taken back: one seal, the loop stops and tells him (14 cases green; the full suites were not run with it) |
| **G2 GAP** | S:1286 | `--backlog` by hand after the first seal releases without a grade | Unlikely: only a person types it | Section 2 |
| **G3 GAP** | L:2946 | One failed read of `c13_result.json` in `_judge` stops the cycle until a person moves two files. Nothing is lost; he is told. Older than this round | Unlikely | Read it there with `_c13_or_refuse`, which already waits one look |
| N1 NIT | L:3111, L:3120 | A child that cannot be ended is waited for twice: 60 seconds, not 30 | Rare | Do not end it again when the refusal is `CHILD_STILL_RUNNING` |
| N2 NIT | L:2073, L:2244 | At a restart, one failed read of the ledger or the journal ends the loop with a notice; one of `cycle.json` ends it on the terminal only. The next start goes on. Older than this round | Unlikely | The same wait of one look |
| N3 NIT | L:2891 | The three stream files at their header and both `children.jsonl` and `cycle.json` lost: the backlog opens again, though the release record shows a graded release | Practically never | Count a release line with route `graded` as proof |
| N4 NIT | T:1773 | No test sees it when a release state that cannot be told is taken as released (planted) | Tests only | One more case |
| N5 NIT | READY, Q6 | It says a waiting child could release a newer staged version. The stage program refuses that: `CANDIDATE_NOT_RELEASED` (S:996) | Words only | Strike the sentence |

## Planted faults (`plant.py`, `out_plants.txt`)

| Planted | Caught |
|---|---|
| Q1: a missing boundary means "run again" | yes |
| Q3: the decision is about the latest draw | yes |
| Q4: a release state that cannot be told counts as released | **no** (N4) |
| Q6: the backlog child has no journal | yes |
| Q9: the time limit is worked out after the start | yes |

**4 of 5.** My first Q9 plant was badly made (it left the early check in) and passed; the proper one is caught. Four extra plants (context not kept, no second grade, nothing withheld, end record no proof) are all caught.

## What I ran

One test process at a time, two threads. Highest peak 0.56 GB. Nothing was killed for memory.

| File | Result |
|---|---|
| `test_loop_real_cycle.py` | all 162 passed, in five runs. One run hit my own time limit after 55 green tests; its last 8 ran again, green |
| `test_loop_real_mode.py` | 83 passed |
| `test_b140_loop_staged_name.py` | 38 passed |
| `test_stage_release_u3.py` | 305 passed |
| `test_u5_grading_output.py` | 42 passed |
| `test_seal_damaged_b133.py` | 56 passed |
| Probes a, b, c | 35, 15 and 21 cases. One was red at first: my probe expected a stage that the program refuses (N5); put right and run again |

- **Fixed paths:** none of these files names `/home/michael/distributed_prng_analysis`. Streams lie under pytest's `tmp_path` (`stream` at T:148, `real` at `test_loop_real_mode.py:124`, `test_stage_release_u3.py:26`, `test_u5_grading_output.py:42`), in a temporary folder (`test_b140_loop_staged_name.py:69`), or in the folder set by `B133_SELFTEST_DIR` (`test_seal_damaged_b133.py:104`). My probes use the fixture at T:148.
- **Not run:** `test_grading_link.py` (it trains), the real Step 6, lane A, the practice suite, `test_first_seal_u8.py`, anything of items 45 and 47.
- **Not done right:** in `probe_b.py` the Q4 case "release record unreadable" damages nothing, so it is a second plain run. The question is answered in `probe_c.py` instead.
- **Left behind and ended:** two stopped child processes of my own runs, ended by their ids.
- **Removed:** `/tmp/l205a_scratch`, my only scratch folder. The package was taken out of my worktree again. Nothing was staged or committed.

Nothing here measures hit rate. TFM is judged only by whether its pools hit more often than k/1000 on draws the sieve never saw.
