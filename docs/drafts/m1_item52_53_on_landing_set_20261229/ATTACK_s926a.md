**BREAK 0, GAP 3, NIT 6. The package can go on.** GAP 1 has a tried two-line correction and GAP 3 a tried test, both in `proposed_s926a.diff`. GAP 2 is the lead's choice: state it as a limit, or add the option to one more entry.

# s926a: the one attack on s923a, items 52 and 53 (the draw time in the grader)

Base: 9691f25ce190afaf4a60a8361cef4758ec5ded0d. The first command printed `9691f25`.
Inputs: `sha256sum -c --quiet SHA256SUMS_lead` in `~/s926a_inputs` printed nothing, exit 0. Every input matches.
Proof and scratch folders: none left. `/tmp/s926a_trees.ECUSB8/` (trees, private git dirs, scratch) was checked for use and removed by its literal path at the end of this job.

## Prior record

Searches run, in this worktree at 9691f25, repository files only:
- `grep -n -i "seal-before-draw\|seal before draw\|items\? 5[23]\b\|item 52\|item 53" docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/PROJECT_FILE_CATALOG.md`
- `grep -rln -i "seal.before.draw\|draw.time.*grader\|grade_draw_time\|draw-times-config" docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/exchange/`
- `grep -n "52\b.*53\|52/53" docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md`
- In code: `grep -rn -i "seal_before_draw\|seal-before-draw"` over `*.py` and `*.json`, and `grep -rn` for every caller of `grade_sealed_ledger`, `grade_ledger`, `load_sealed_grading`, `_grade_one` and `grade_record`, and for `--pool-source`.

Documents found:
- `docs/TODO_CONSOLIDATED.md:299`: owner, 2026-12-09 08:46: "Q2 seal-before-draw-time as a switch, off by default, after the first practice runs".
- `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:66` and `:94`. Line 94 says: "Preserve the owner-approved live-only scheduled cutoff extension in the existing seal machinery; it is not required before the first practice runs. Resolve the conflicting activation records with Michael once."
- `docs/exchange/from_beta/X-6P2-SCRAPER_R2_BETA_REVIEW.md:87`: "The required seal-before-draw switch has neither a unit nor a gate … require its enabled state before the counted route".
- `docs/exchange/to_beta/X-6P2-SCRAPER_R3_ALPHA_REPLY_rev8.md:88` and `:122`: "With the seal-before-draw switch on, which is a condition of counting (§5.4.6) …".
- The owner's words of 2026-12-27 2:16 PM, as the order quotes them: "Activation remains subject to my authorization."
- No code holds an earlier switch of this kind. The only `U7` hits are other units.

Each item this report raises:
- GAP 1 (the policy reader), GAP 2 (other entries that write grades), GAP 3 (the test gap on the cut grade): NEW.
- NIT 1 (the preview) and NIT 4 (the config changing between Step 6 and the grade): ALREADY RECORDED, as limits in `READY_s923a.md` ("Limits, plainly").
- NIT 2, NIT 3, NIT 5: NEW.
- NIT 6: ALREADY RECORDED (strategy `:94` and the two scraper exchange files). READY does not cite the activation conflict.
- No item CHANGES A RULING.

Not searched: the host, the ser8 archives, the private repository, project files that are not in the repository, `logs/e2e_session/` (git-ignored).

## Findings

### GAP 1: the switch is read by a second reader of the same file, and is silently off in cases where real mode is on
- **Where:** `agents/watcher_loop.py:2839` (package line numbers), `LoopRunner._draw_times`: `read_owned_json(os.path.join(self.ws.root, POLICIES_NAME))`.
- **The two readers:** real mode itself is decided from the same file by `real_switch_on` (`:371`), which uses `chapter_13_triggers.read_trigger_policy`. `read_owned_json` returns nothing for a path reached through a link (`:1758`), and nothing for any read error.
- **Inputs (made-up workspace):** `real_loop` on and `grade_draw_time` `{"mode": "on"}` in all cases. In one case `watcher_policies.json` is a link to a file with these settings.

| Case | `real_switch_on` | `_draw_times()` |
|---|---|---|
| plain file | True | the config path |
| the same file, reached through a link | True | None |
| `"mode": "On"` | True | None |
| `"grade_draw_time": "on"` (bare string) | True | None |
| block lost in an edit | True | None |

- **What happens:** in each None case the real loop grades without the comparison and says nothing. Neither `grade_call.json` nor the grade line says that the check was not made. A counted grade made then is final and is never graded again, even after the setting is put right.
- A missing policy file or broken JSON is not silent: real mode is then refused at load (`WORKSPACE_MODE`, `:337-340`), and nothing is graded.
- **How shown:** run. `scripts/probe2.py`; logs `logs/new/probe2.log`, and `logs/fix/probe2.log` with the correction.
- **Smallest correction:** read the block with the reader that decides real mode from the same file, so that the two agree. This is two lines in `proposed_s926a.diff`. Tried: the link case then passes the draw times; G58 and all 41 lane A gates pass (`logs/fix/laneA.log`), and the two loop cases pass (`logs/fix/lrc_fix.log`).
- **Left open:** an unknown mode value, or a lost block, is still read as off without a word. A one-time notice for it would be a new notice code, so I did not add it. That is the lead's call.

### GAP 2: Chapter 13 run by hand on the real ledger writes final grades without the comparison
- **Where:** `chapter_13_diagnostics.py`, the main entry with `--pool-source sealed` (`:1814-1826`). It writes grades (`write_grades=not args.dry_run`) and has no `--draw-times-config`.
- The orchestrator run by hand without the flag does the same. Only the loop's own grade call passes the option.
- **What happens:** with the switch on, a person who runs either program on the real stream's ledger writes counted, final grades for late pools. Final lines are never graded again (`final_lines`, `pool_contract.py:2282`). The loop later accepts that grade: `real_seal_grade` takes any governing state.
- Probe P2 shows the second half. A line made GRADED_HIT without the check stays GRADED_HIT when graded again with the check. The due grade stays counted, and the sealed block then records `draw_times_config` (path and sha256) beside it.
- **How shown:** reading, plus run P2 (`logs/new/probe1.log`).
- **Smallest correction:** either state in READY that only the loop's grade call makes the comparison, or give the diagnostics CLI the same option (about 3 lines). Not in my diff.

### GAP 3: no test covers a cut grade that goes on with the switch on
- **Where:** `agents/watcher_loop.py:3135-3139`, `grade()` on a retry.
- **What I did:** planted fault M2. On a retry, `argv` is rebuilt without the draw times.
- **What happened:** M2 passed all 34 cases of `test_loop_real_cycle` that cover cuts, kills, retries and items 52/53 (`logs/f_M2/lrc_m2.log`).
- **What the real package does:** right. My test `test_s926a_cut_grade_with_the_switch_on` cuts the grade after the grader wrote it, and the next look finishes the cycle. Both grade calls carry `--draw-times-config`, the late pool is ERROR_NOT_FROZEN exactly once, and the version is released (`logs/probe/cutprobe.log`: pass). The same test fails on M2 (`logs/f_M2/cutprobe.log`).
- **Smallest correction:** add that test. It is in `proposed_s926a.diff`; its text is also in `scripts/probe_cut_grade_test.py.txt`.

### NIT 1: the preview before the release says "healthy" for a pool the grader will refuse
- **Where:** `chapter_13_diagnostics._pre_release_preview` (`:1344`), called by the loop at `agents/watcher_loop.py:3005`. It does not get the option.
- **Inputs:** seal at 09:00:01, draw time 09:00:01.
- **What happens:** the preview says `{"status": "RELEASE STATUS UNAVAILABLE", "checked": "DATASET AND SEALED GRADING ONLY"}`, which is its healthy answer. The real grade is `ERROR_NOT_FROZEN` "…not before the draw time 2000-01-11T09:00:01Z".
- The loop reads only its exit code (0 in both cases), and its log in `loop_runs/` is written again at each look. Nothing decides by it. READY states it as a limit.
- **How shown:** run P1.
- **Correction:** none needed; or pass the flag to the preview (it needs GAP 2's option in the diagnostics CLI).

### NIT 2: the sealed block names the config read even when the due grade was made without it
- **Where:** `chapter_13_diagnostics.py:516-517`.
- **What happens:** in P2 the block has `draw_times_config` while its `due_grade` is a final GRADED_HIT from an earlier call without the check. Only the grade line shows the difference: it has no `draw_time_utc`.
- **Correction:** one sentence in READY: `draw_times_config` names what was read, not what each grade was checked against.

### NIT 3: the orchestrator's refusal without `--pool-source sealed` is untested
- **Where:** `chapter_13_orchestrator.py:207-208`.
- **What happened:** planted fault M3 removes both lines. `test_stage_release_k3` (17 passed) and `test_b161_sealed_write_back` (52 passed) stayed green.
- These are the two lines that READY offers to drop for the size limit.

### NIT 4: the config can change between Step 6 and the grade
- The loop's late notice and Step 6's limit read the config at Step 6; the grader reads it at grading time.
- After an edit of the draw times, a pool the loop judged in time can be refused with no notice of its own, and the reverse.
- The draw time used is named in the grade line (on a counted grade) or in the reason (on a refused one), and the config's sha256 is in `c13_result.json`. READY states this as a limit. Shown by reading.

### NIT 5: if only Chapter 13's own read of the config fails, the cycle stops on the second failure
- **The ordinary case is met:** `_run_child` asks `_child_seconds` (`:3206`), which reads the stream's config through `_scraper_config` before Chapter 13 starts. An unreadable config is therefore `LOOP_REAL_REFUSED`, told once per event (`_refused_by`, `:2880`). Nothing is graded, the release waits, and the loop goes on by itself when the config can be read again.
- **The rare case:** if the config becomes unreadable between that read and Chapter 13's own read, it is a Chapter 13 error. The first one is tried again at the next look; a second one in the same cycle stops it for the person (`_once_more`, `:2519`).
- Shown by reading.

### NIT 6: READY's prior record leaves out the activation conflict
- Strategy `:94` asks to "Resolve the conflicting activation records with Michael once". The scraper exchange files (`X-6P2-SCRAPER` R2 Beta `:87`, R3 Alpha `:122`) call the switch "a condition of counting (§5.4.6)" and ask for its "enabled state before the counted route".
- The owner's words of 2026-12-27 2:16 PM ("Activation remains subject to my authorization") answer this, and the package ships `off`.
- READY should cite both records and his answer. A records point, not code.

## The questions

**1. Off is today: yes.** Shown by run.
- KE11 compares the grade lines and Chapter 13's sealed block with 9691f25. It now reads the base through `git show 9691f25` in a real git checkout, and it passed.
- g21 (default parity) passed. The builder could not run it.
- Every listed file is green on the package tree with a git checkout (table below).
- Replay with the setting on passes nothing (G58, run). The `_draw_times` matrix for replay and practice gives None (G58).
- Not tried: a whole practice loop run with the setting on. Practice workspaces have `ws.real = None`, the first test in `_draw_times` (`:2837`).

**2. On: can a pool sealed at or after the draw time still be counted?**

| Road | Result | How shown |
|---|---|---|
| A cut grade that goes on | Not counted: both calls carry the option | run, my test |
| A second call on the same version | Not counted if the first call had the check. A final grade from before the switch stays counted. | P2 |
| A version that waited | Same `grade()` path; the setting is read again at each call | reading |
| The first version of a stream | The backlog release has no pools | reading |
| A corrected version | The check sits before the publication records and does not depend on the lineage | reading |
| The governing grade among arms | Every line is checked; the primary arm governs | reading |
| A receipt repaired later | The earliest `durable_utc` counts (`_receipt_times`), so a later receipt cannot move a seal earlier | reading |
| A damaged policy | Broken JSON or a missing file: real mode refused, nothing graded. A damaged block or a link: silently without the check (**GAP 1**) | run |
| A config change between Step 6 and the grade | NIT 4 | reading |
| Chapter 13 run by hand | **GAP 2** | reading, P2 |

**3. On: can a pool sealed in time be refused, or a draw be stuck?**
- The clock change and the evening draw across midnight UTC: the loop and the grader use the same `scheduled_epoch` on the same config. KE10 maps 2026-03-08 midday to 20:00Z, evening to 2026-03-09 01:30Z, and 2026-11-01 evening to 02:30Z next day (run, green).
- A target graded several versions late: the draw check runs only once the target is in the version; before that the line is PENDING and not final (reading, `pool_contract.py:1686-1688`).
- A config that cannot be read for a while: NIT 5. The loop goes on by itself, the owner is told once, nothing is graded, and the release neither goes ahead without the grade nor is lost.
- I found no road that refuses a pool sealed in time, apart from an edit of the config (NIT 4).

**4. Do two places disagree?**

| Place | With such a grade | Untrue? |
|---|---|---|
| The loop's late notice (`by_rule`) | "The grader decides by its own rule whether it counts." | No: true with the switch on and off |
| `real_seal_grade` | Takes any governing state | No |
| The preview | Says healthy | Yes, untrue words (NIT 1), but nothing reads them to decide |
| The release rules | `RELEASE_STATES` holds ERROR_NOT_FROZEN (`scripts/stage_release.py:1505`): released, not counted | No |
| The totals | Count only `IN_HIT_RATE` | No |
| The miss streak and so the retrain trigger | `miss_streak` skips ERROR_* (`pool_contract.py`, `miss_streak`) | No |
| The console's reader of grades | No reader outside `pool_contract.py` lists the grade fields (grep for `outcome_known_utc`): the new `draw_time_utc` is ignored | No |
| B161 write-back | Counted due grades only | No |
| The random control pools | Practice only; neither TFM's practice grades nor the control's get the check, so they stay comparable | No |

**5. Final grades from before the switch.**
- They stay as they are (P2: GRADED_HIT before, GRADED_HIT after, no new line).
- Nothing is graded twice.
- One ledger line can carry two lines on one version under two rules only when the first was not final. P3: ERROR_SEAL_UNPROVEN without the check (no outcome-known record), then ERROR_NOT_FROZEN with it. The final one governs; that is the grader's design for a grade that was not final.

**6. Three planted faults of my own**, none of them one of the builder's F1-F6 (`scripts/faults.py`; logs under `logs/f_M*`):

| Fault | Line | Caught? |
|---|---|---|
| M1: `grade_sealed_ledger` does not pass `draw_times` on to `grade_ledger` | `pool_contract.py:2406` | yes: KE10 "before: times …" |
| M2: a retried grade call is rebuilt without the draw times | `agents/watcher_loop.py:3138` | **no** by the package's tests (34 loop cases); yes by my test (GAP 3) |
| M3: the orchestrator refusal removed | `chapter_13_orchestrator.py:207-208` | **no** (k3, b161) (NIT 3) |
| M4: the comparison uses `generated_at_utc` instead of the durable seal time | `pool_contract.py:1715` | yes: KE10 "at: GRADED_HIT" |

## What I found right
- The comparison is live only. It sits after the publication check and before the outcome-known checks, so a late seal is final ERROR_NOT_FROZEN even while the outcome-known log is missing.
- Without the draw times, every byte is as before (KE11, run).
- An unreadable or refused config raises before anything is appended (KE10, run).
- The evening draw and the days the clocks change are mapped right (KE10).
- Real mode only: replay and practice pass nothing (G58).
- A cut grade goes on with the check (my test).
- The release goes on without counting the late pool (the loop test `[on]`).
- `by_rule` stays true.
- B161, the totals, the miss streak and the release rules agree with the new answer.

## Test runs (package tree, a `git archive` tree of 9691f25 with the package applied)
- Every command began with `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY CUDA_VISIBLE_DEVICES=` and `PYTHONPATH=.:tests`, through `~/venvs/torch/bin/python3`, one file at a time, in the foreground (one exception, below).
- **The git checkout** was not made as `gitenv15.sh` does it, through the main repository's worktree folder. I made a private git folder in `/tmp/s926a_trees.ECUSB8/gd_new` (and `gd_base`) with `HEAD` = 9691f25…, `objects/info/alternates` pointing read-only at the repository's objects, and `git read-tree HEAD` plus `git add -A` into its private index. The reason: no test could then write a ref or index into the real repository. No commit, clone, config or remote command was run by me.
- **The path check:** each file was grepped first for `/home/michael`, `distributed_prng_analysis` and real dataset, pointer, ledger and seal names. Every hit stays inside the tests' own temporary or made-up folders: names such as `daily3_current.json` or `sealed_pools.jsonl` written under `tmp_path` or the tree's `data/`, and the two comment lines in lane A that the builder also noted. So every listed file ran.
- **Memory:** the highest peak was 768 MB (`test_b161_sealed_write_back`). No file passed 3 GB, and none was killed.

| File | Result |
|---|---|
| test_practice_loop_item54 (74 cases, 6 parts; scratch `--basetemp` outside the tree) | 74 pass |
| test_practice_random_control | 34 pass |
| test_outcome_known_setup_command | 91 pass |
| test_seal_damaged_b133 | 56 pass |
| test_b161_sealed_write_back | 52 pass |
| test_b183_ledger_header | 18 pass |
| test_watcher_loop_lane_a (script form) | 41 pass, g21 included |
| test_stage_release_k3 | 17 pass, KE10 and KE11 included |
| test_loop_real_cycle (4 parts) | 170 pass |
| test_first_seal_u8 | 344 pass |

- All the reds of READY (git-based cases, practice setup) are green with a git checkout. No red was left to compare with a tree without the package.
- `test_practice_loop_item54` first ran whole and hit my 540 s limit, after 46 cases had passed (`logs/new/item54.log`). Its part 3 also hit 560 s, inside `test_three_retrains_in_the_loop` (`logs/new/item54_p3.log`). That case then ran alone (396 s, pass). All 74 ids then passed in parts 0, 1, 2, 3a, 3b and 4.

## What I did not try
- A whole practice loop run with the setting on.
- `chapter_13_diagnostics.py --pool-source sealed` run as a program on a fixture. GAP 2 is by reading, plus P2 on the grader.
- Mutant modes (`--mutants`) of any file.
- `test_b183_reader_survey` and the other files on READY's list that are not on mine.
- Any file on the forbidden list.

## Process notes
- One command (item54 parts 2 and 3) ran past the tool's 10-minute limit, and the harness moved it to the background. That broke the rule against background processes; I did not choose it. Part 3 went on alone under its own `timeout 560` and ended by it (rc 124). I started no other test until the notice that it had finished.
- Other pytest processes on the machine (`/tmp/s925a_trees…`, and a `test_loop_real_cycle` run) were not mine. I did not touch them.
- My probes P1 to P3 (`scripts/probe1.py`) and P4 (`scripts/probe2.py`) ran on made-up files under `/tmp/s926a_trees.ECUSB8/probe_work` only.

## Files here
- `ATTACK_s926a.md`
- `proposed_s926a.diff`: on 9691f25 plus the package; `git apply --check` passed on a fresh archive tree with the package applied.
- `scripts/` (`run1.sh`, `runchunk.sh`, `faults.py`, `probe1.py`, `probe2.py`, `probe_cut_grade_test.py.txt`)
- `logs/new/`, `logs/f_M1` to `logs/f_M4`, `logs/fix/`, `logs/probe/`
- `SHA256SUMS`
