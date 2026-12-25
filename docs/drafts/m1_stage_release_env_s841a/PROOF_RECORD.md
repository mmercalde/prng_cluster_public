# The card setting of the stage tool: proof record (finisher, 2026-12-25)

**Package:** `package_s841a.diff` (two files, sums of `landing_paths.txt`), built by Claude s841a, attacked by s843a (BREAK 0, GAP 1, NIT 1), and one line of the finisher in `tests/test_practice_streams.py` (`finisher_optin.diff`). No switch: it acts from the landing on.

**The one line.** The first run of the proof showed one red of its own, green on main: `test_opt_in_no_importer`, check `A-OPTIN`. It lets only `agents/watcher_agent.py` and `scripts/practice/run_practice_loop.py` name the practice runner and leaves two test files out by name; gate KE8 of this package names the runner in `tests/test_stage_release_k3.py`. That test file is now left out beside the other two. No program is concerned.

**Tests, all on VM101, 2026-12-25, one file at a time, without the card, the 54 lines of `PROOF_LIST_s841a.md`:** 1:10 to 1:19 PM, 44 files on item 6's tree (`0d4f19c`) plus the package: 41 green, among them `test_practice_loop_item54` 46, `test_item54_inputs` 67, `test_stage_release_u3` 305, `test_scraper_u4` 161, `test_watcher_loop_lane_a` 30, `test_step23_auto_proof` 21. Red with the failure recorded on main: control KX0 of `test_stage_release_k3` (its 15 gates pass) and `test_registry_ll_register`. The third is `test_practice_streams`, above; six more of its checks failed in that run only because the runner had put its scratch folder outside `data/`. 1:31 to 1:40 PM on the staged tree with the one line: the other ten files and `test_practice_streams`, all green.

**Not shown here:** no real step has run with it; the second practice run is the first one, without naming the card itself.
