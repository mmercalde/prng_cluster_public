# l076a: last attack on item 41 (row B203), package lm41

**BREAK 0, GAP 2, NIT 3.** The package adds one test file and changes nothing else. Nothing in it can stop a gate case any more. Every finding of the earlier attack inside the package is fixed or gone; what lies past the command line stays a stated limit.

## Prior record

Searches run:
- `grep -rlE --exclude=LEDGER.md 'B203|Step 2 off versus on|item 41|item 29'` over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (includes the requests), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange`: 8 files, the same count as the READY.
- `git ls-files docs/drafts | grep -iE 'item41|b203'`: nothing.
- `~/l076a_inputs`: `sha256sum -c --quiet SHA256SUMS_lead` exit 0, no output.

Found: row B203 (`docs/TODO_CONSOLIDATED.md:500`, OPEN); v1.4a, row 41 (`docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:100`, "not a new independent gate"); the earlier attack `ATTACK_l052a.md`.

| Item | Label |
|---|---|
| GAP-1, GAP-2, NIT-1, NIT-2, NIT-3 | NEW |
| Nothing past the command line is checked | ALREADY RECORDED (`ATTACK_l052a.md` GAP-5; READY, Limits) |

Nothing changes a ruling. Not searched: the host, SER8, the private repository, `logs/` (owner ruling files), project files outside the repository.

## How it was run

HEAD `36c0a3b`, which already holds item 6. Two `git archive HEAD` trees; `package_lm41.diff` applied to one with no offset, and the file and both diffs have the READY's hashes. No GPU, one test process at a time, highest measured peak 142 MB, no memory stop.

**Fixed paths.** No `/home/michael` path is in the three test files or their fixtures.
- `tests/test_item41_watcher_step2_argv.py:97-108`: all paths under pytest's temporary folder.
- `tests/test_walk_forward_gate_apply.py:61`: gate state, pointer and records under a `mkdtemp` folder; its command-line tests replace the committed state root (`:920`).
- `tests/test_walk_forward_gate_e2e.py:99`: a made-up `daily3.json` under pytest's temporary folder; its output goes to `data/` in my own tree.

## 1. The earlier findings

| Finding of l052a | Now | Run |
|---|---|---|
| GAP-1 lines inside the case had no test (P18-P23) | gone with its code | tree comparison; `out/p4_place.txt` |
| GAP-2 three checks without a test, program name compared with itself | fixed: P3, P4, P10, P11 and W6 caught | `out/replay_old_in.txt`, `out/replay_old_out.txt` |
| GAP-3 the check wrote its own parameters | fixed: G1 and G2 caught; the binding is still added by hand, stated | `out/replay_old_out.txt`, `out/p2_overlay.txt` |
| GAP-4 a stop could use up a gate try | gone with its code | as GAP-1 |
| GAP-5 nothing past the command line | not fixed, stated as a limit | L1-L3, J1, S1 not caught |
| NIT-1 READY on another base | changed: see NIT-1 below | |
| NIT-2 result line not carried on | gone with its code | |
| NIT-3 a case of on against on not checked | gone with its code | |
| NIT-4 off arm sent nothing | fixed: the gate's own `off` is sent, and the bare request is kept | `out/p1_trace.txt` |

The probes p1 and p2 needed new imports because the check moved. p5 asked how the check behaves inside the driver; the driver no longer has it, so p5 has nothing to run on. p1 shows no write, child start or network use during the check.

## 2. The two yes/no questions

- **Only one test file changes: true.** `diff -rq` of the two trees names that file only. The driver has the commit's hash (`04f1964d...`).
- **Nothing can stop a gate case: true.** No other file names the check. The driver's own `run_origin`, with made-up draws and stopped before its first program, gives the same output on both trees in all eight situations.

## 3. The test on this commit

| Run | New | Base |
|---|---|---|
| `test_item41_watcher_step2_argv.py` alone | 14 pass | absent |
| `test_walk_forward_gate_apply.py` | 77 pass, 1 skip | 77 pass, 1 skip |
| `test_walk_forward_gate_e2e.py` without its real case | 9 pass | 9 pass |
| all three together | 100 pass, 1 skip | not applicable |

- My first runs had one red, on both trees: `test_L3_plan_only_frame_over_active_slice_refused`. A `git archive` tree has no `data/` folder. With an empty one, it passes (`out/suites_first_no_data_folder.txt`, `out/suites_with_data_folder.txt`).
- The order with this test last was run only without that folder: 99 pass, 1 skip and that same red.
- The skip needs a git worktree.

## 4. Faults outside the package

**The earlier faults:** all 14 in WATCHER and the manifests (W1-W7, M1-M7) are caught, and so are G1 and G2. L1-L3, J1 and S1 are not: 16 of 21.

**Mine:** 14 of 18 caught (`out/replay_new_out.txt`).

| Fault | Result |
|---|---|
| N1 gate gives Step 5 another key | caught by `test_main_on` |
| N2 gate sends Step 5 `off` when on | caught by `test_main_on` |
| N3 WATCHER drops `step2_apply` for Step 5 only | caught by `test_main_on`, `test_main_off` |
| N4 WATCHER keeps the default config for Step 3 only | caught by `test_main_on` |
| N5 manifest default `on` hides a gate that drops it | caught by `test_main_off` |
| N6, N7 Step 5 manifest default `on`, or an old binding | caught by `test_main_off` |
| N8 WATCHER drops the setting only when the loop calls it | **not caught** (GAP-1) |
| N9 the loop never merges the gate's settings | **not caught** here; `test_walk_forward_gate_loop_hook.py:261-263` on main asserts it (read, not run) |
| N10 the gate's hook renames the binding key | **not caught**; stated limit. By reading, Step 5 then takes the same file by default (`meta_prediction_optimizer_anti_overfit.py:4734`) |
| N11 gate's off arm says on | caught by `test_main_off` |
| N12 command cut short before the child starts | caught by `test_main_on`, `test_main_off` |
| N13 every option written twice | caught by `test_main_on`, `test_main_off` |
| N14 Step 3's default config is another file | caught by `test_main_off` |
| N15 the gate writes the config but returns no path | **not caught** here; stated limit. `test_g22_hook_merges_and_names_gate_source` on main catches it (run) |
| N16 WATCHER starts Step 3 with a program other than bash | caught by `[wrong_program]` only, through its literal `"bash"` |
| N17 Step 5 started from another script | caught by `test_main_on`, `test_main_off` |
| N18 gate swaps the two steps' settings | caught by `test_main_on` |

## 5. Does it compare with itself?

No. The parameters come from the gate's `step_params_for`; the expected option names, values and program names are written in the test (`:68-81`). G1, G2, N1, N2, N11 and N18 change only the gate, and all are caught. Two inputs are supplied by the test: the config path (materialising is replaced) and the binding.

## 6. Off is off

Same on both trees, by run: the driver's `--help`, WATCHER's `--help`, the eight `run_origin` situations and the two gate suites. No product file differs. A full case was not run, by the brief.

## 7. Withdrawn test

No line rests on it. The search gives two hits in the READY and none in the test: "counted 8 matching paths", and "a counted try" in the cut table, which only says why the call was removed.

## 8. Faults in the package's own lines

P1-P17: 17 of 17 caught. Mine: 11 of 18 (`out/replay_new_in.txt`).

| Fault | Result |
|---|---|
| P1 | `test_on_argv_planted_faults`, `test_off_rejects_joined_step5_config` |
| P2, P17 | `test_main_on`, `test_main_off` |
| P3 | `test_no_child_command` |
| P4 | `[wrong_program]` |
| P5 | `[drop_apply]`, `[apply_off]`, `[joined_apply]` |
| P6 | `[only_step5_wrong]`, `test_off_rejects_joined_step5_config` |
| P7 | `[drop_binding]` |
| P8 | `[old_config]`, `[joined_config]` |
| P9 | `[joined_apply]`, `[joined_config]` |
| P10 | `test_off_rejects_joined_step5_config` |
| P11 | `test_on_rejects_repeated_step5_config` |
| P12 | `[wrong_option]`, `test_off_rejects_joined_step5_config` |
| P13 | `test_on_argv_planted_faults` |
| P14 | `test_main_on` |
| P15 | `test_main_off` |
| P16 | `[drop_binding]`, `[only_step5_wrong]` |
| Q1 Step 5 given Step 3's settings | `test_main_on` |
| Q2 bare request never made | `test_main_off` |
| Q3 off arm expected to say nothing | `test_main_off` |
| Q4 binding also given to the off arm | `test_main_off` |
| Q5 program names from WATCHER's own table | not caught |
| Q6 clause for a joined copy beside the separate one removed | not caught |
| Q7 Step 5 manifest not copied | `test_main_on`, `test_main_off` |
| Q8 dataset guard removed | not caught; the guard is never reached unless P17 also happens |
| Q9, Q10 expected values read back from the gate | not caught |
| Q11 hand-written parameters again | not caught |
| Q12 Step 3 not checked | `test_on_argv_planted_faults` |
| Q13 freshness says fresh | `test_main_on`, `test_main_off` |
| Q14 preflight stand-in fails | not caught; WATCHER went on and built the same command, so it is no real fault |
| Q15 joined form not counted for Step 5 | `test_off_rejects_joined_step5_config` |
| Q16 option's value not read | `[apply_off]`, `[old_config]`, `[only_step5_wrong]` |
| Q17 only the first problem reported | `[wrong_option]` |
| Q18 `--step2-config` on Step 3 not noticed | `[wrong_option]` |

## Findings

- **GAP-1 (unstated limit).** The test calls WATCHER's `run_step` without the loop's hook, while every gate cycle passes one (`agents/watcher_loop.py:1800`). A fault that appears only on that route is not seen (N8). Today there is no difference: with a stand-in hook both commands are the same (`out/p6_loop.txt`). The applied-values recorder that a gate cycle also carries was not probed.
- **GAP-2 (untested lines).** Going back to a comparison with WATCHER's table or the gate's own values (Q5, Q9, Q10), or to hand-written parameters (Q11), turns nothing red. Nor does removing the clause at `:90` for a joined copy beside a separate one (Q6). The lines are right today.
- **NIT-1.** The READY's base is `496fa25`, the brief's is `36c0a3b`; CLAUDE.md refuses a READY whose base differs from the brief's. No file the test reads or loads changed between them. One cited line moved: B203 is now `docs/TODO_CONSOLIDATED.md:500`, not `:498`.
- **NIT-2.** A temporary folder with `"; "` in its name makes 6 of the 14 tests fail, because the test splits its message there (`:174`).
- **NIT-3.** Writing Step 3's manifest default out as `"off"` instead of `null` turns `test_main_off` red, though the meaning is the same (run).

## 9. Is each READY sentence true?

**True, by run or reading:**
- the search count, the hashes and that the patch applies;
- the driver matches the base;
- 14 pass, and 31 of 31 faults caught. All 31 failure counts equal mine;
- the cut table, the limits, and the cited lines in the test, WATCHER, the gate, the launcher, the job generator and Step 5.

**True on its own base only:** `TODO_CONSOLIDATED.md:498` (NIT-1).

**Not checked:** the runs under `/tmp/lm41-proof` (ll41 baseline, the three reds before the move, the scratch-index check), and that the round delta applies to the ll41 state.

**Left out:** GAP-1.

What is left, on this base:
- `tests/test_item41_watcher_step2_argv.py:33`: `run_step` called without the loop's hook.
- `tests/test_item41_watcher_step2_argv.py:68,90`: GAP-2.
- `run_step3_full_scoring.sh:357,377,441`, `generate_step3_scoring_jobs.py:375`, `meta_prediction_optimizer_anti_overfit.py:4953`: past the command line, stated.
- `docs/TODO_CONSOLIDATED.md:500`: B203 stays OPEN; the first real case has not run.

## 10. The smallest part that does the job

| Part of the one hunk | Needed | Why |
|---|---|---|
| `_watcher_child_argv`, `check_watcher_step2_argv` (`:24-94`) | yes | the missing assertion |
| fixture, `test_main_off`, `test_main_on` (`:97-119`) | yes | run it on the shipped manifests; these two caught every caught WATCHER, manifest and gate fault except N16 |
| `test_on_argv_planted_faults`, `test_no_child_command`, the two `rejects` tests (`:122-225`) | no, for the requirement | they test the assertion, not WATCHER. Without them most of P1-P17 would go unseen |

## Clean-up

Both trees and all scratch, one folder `/var/tmp/l076a_t`, are removed. The 265 older `/var/tmp/s38u3_*` folders that l052a reported are still there; I did not make them and left them alone.

Nothing here measures hit rate.
