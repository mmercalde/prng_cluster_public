# M1 item 25 part b landing: targeted proof list (s810a)

Base: `aaea577369351f6b16f125e6db9e0b83bea727a0`.

**57 lines: 56 to run, and one the lead decides (line 57). Not run here**: s810a runs no test and no program of the repository. The proof is the finisher's. Rule: `CLAUDE.md` proof routine item 1, NEW only, one form per file (pytest where pytest collects something, else the script form). BASE results must be those of `aaea577`, or of a docs-only commit after it (proof routine item 2).

**No test has run on `aaea577` with part b.** The builder (cx-lm25) and the last attack (l109a) ran on `8b4c015` with the package; Gemini ran nothing. Between `8b4c015` and `aaea577` none of the five package files and not `pool_contract.py` changed (`git diff --stat 8b4c015 HEAD -- <those six>`: empty). Part a's landing proof ran on `36c0a3b` and `d563a51` with part a, not part b.

Changed paths: `agents/watcher_dispatch.py`, `agents/watcher_trigger_approval.py`, `chapter_13_orchestrator.py`, `chapter_13_triggers.py`, `tests/test_watcher_trigger_approval.py` (the package; all five modify), `docs/TODO_CONSOLIDATED.md`, `docs/exchange/GEMINI_LEDGER.md`, and new documents only.

## How the list was made (on a `git archive aaea577` tree with the package applied)

- **A**, every test file that imports or names a changed path: `/bin/grep -rlE 'watcher_dispatch|watcher_trigger_approval|chapter_13_orchestrator|chapter_13_triggers' tests/` (32 hits) and the same pattern over every `*.py` and `*.sh` outside `tests/`, kept to root `test_*.py` (2: `test_phase_8_soak.py`, `test_task_8_4.py`). Left out as not test files: `tests/fixtures/e2e_vote_harness_rev5.py.txt`, `tests/fixtures/loop_replay/loop_harness.py`, `tests/fixtures/loop_replay/observer/sitecustomize.py` (helpers that the A files `test_e2e_vote_ll5.py` and `test_loop_entry_replay.py` start), `scripts/proof_select.py` (a script, its test is line 16), `run_soak_c.sh` (a soak run, not a test), and `docs/drafts/b161_landing_prep_20261223/records/tests_s589a.py` (a record). 31 lines.
- **B**, `docs/PROOF_CORE_LIST.md`: 14 entries; `tests/test_watcher_dispatch_nollm_notify.py` is already in A, so 13 lines.
- **C**, because the to-do changes, every test file under `tests/` that names `TODO_CONSOLIDATED` or `todo_landing_check`: 9; `tests/test_proof_select.py` is already in A, so 8 lines. The same 9 as item 41's list.
- **D**, existing end-to-end tests that reach `agents/watcher_dispatch.py` only through a program they start: `scripts/walk_forward_gate.py:53` imports `agents`, whose `__init__.py:32` imports `agents.watcher_agent`; the four gate files part a's list carried as D. 4 lines.
- **L**, because the Gemini ledger changes: one test file of the relay names `GEMINI_LEDGER` (found by the grep's list output). It was not opened: a command naming that file names the relay, which the session's rules refuse. Line 57.
- Forms by reading (my own text script on the tree): a file with `def test_` is pytest, otherwise the script form; "main guard" means it also has `if __name__ == "__main__"`. **git** = lines that call `git` as a program (`["git"` or `("git"`). **Fixed paths** = `/bin/grep -noE` for `/home/michael…`, `~/…`, `/tmp/…`, `/dev/shm…`, `/var/tmp…`, with line numbers.
- **Last result** is the latest one I found in a record on main or in the given inputs: l109a (`records/item25b_gemini_r2_20261224/ATTACK_l109a.md`, "Test runs", on `8b4c015` **with part b**); otherwise part a's proof (`docs/drafts/m1_item25_landing_set_s757a/PROOF_RECORD.md`, SER8 on `36c0a3b` and VM101 on `d563a51`, **with part a only**); or the later records named on the line.
- `land_defaults`: not run. Step 5 and the landing path do not change.

## Machines (`CLAUDE.md` section 3a, as on `aaea577`)

- **VM101 only:** lines 13, 14 and 39 (timing or host name), line 11 (part a and item 45 ran it there; alone and last).
- Every other file: VM101; the Kamrui (`MemoryMax=4G`, `MemorySwapMax=0`, at most six jobs, 8 GB available at start); or SER8 (a fresh clone under `~/tfm_proofs/`, `capjob.sh`, 6 GB cap, two jobs, never two training suites together). Peaks are not measured here; l109a: "Nothing was killed for memory". A file killed at the limit on the Kamrui is told to the owner at once and may be rerun on VM101 alone.
- **Need git history** (a clone, not an archive tree): lines 25 and 28 (l109a: red on an exported tree until they could read git data), line 42.
- No line needs a GPU. Run with `CUDA_VISIBLE_DEVICES=` (the builder also hid HIP and ROCr devices).

| # | Group | File | Form | git | Fixed paths found | Last result | Notes |
|---|---|---|---|---|---|---|---|
| 1 | A | `tests/attack_s386a/test_attack_s386a_b160.py` | pytest | 0 | none | green (part a, SER8) |  |
| 2 | A | `tests/attack_s388a/test_attack_s388a_b160.py` | pytest | 0 | none | green (part a, SER8) |  |
| 3 | A | `tests/s109h_dispatch_nollm_notify_mutants.py` | script | 0 | none | green (part a, SER8) |  |
| 4 | A | `tests/test_b160_step1_run_identity.py` | pytest | 0 | none | green (part a, SER8) |  |
| 5 | A | `tests/test_b161_sealed_write_back.py` | pytest | 2 | none | green (part a, SER8) |  |
| 6 | A | `tests/test_b179_no_final_before_target.py` | pytest | 0 | none | green (part a, SER8) |  |
| 7 | A | `tests/test_c13_audit_result_g.py` | pytest | 0 | none | 10/10 with a tree of `2eb65de` (l109a, part b) | `G_BASE_ROOT` = a tree of `2eb65de`, else GA2 is red (9/10); `G_SELFTEST_DIR` under NEW |
| 8 | A | `tests/test_chapter13_previous_result.py` | pytest | 0 | none | 89 passed (l109a, part b) | Not on part a's list (landed after it, `496fa25`) |
| 9 | A | `tests/test_e2e_vote_ll5.py` | script | 0 | none | green (part a, SER8) | Starts `tests/fixtures/e2e_vote_harness_rev5.py.txt` |
| 10 | A | `tests/test_grading_link.py` | pytest | 2 | `/var/tmp` `:1137`; `/dev/shm` `:1137` | red on main: G61 (part a SER8; item 45 VM101); `--only G53` 1/1 (l109a, part b) | `GRADING_SELFTEST_DIR` under NEW |
| 11 | A | `tests/test_ll6_inference_bundle.py` | script | 4 | `/tmp/matplotlib-` `:23`, `:104`, `:117`, `:951`, `:965` | green, 16 of 16, 17 of 17 planted faults (part a, VM101); green (item 45, VM101) | **VM101**. `--out` under `<NEW>/data/`. Alone, and last (its out dir reds brief-I mutants) |
| 12 | A | `tests/test_ll7_signed_attribution.py` | script | 0 | none | green (part a, SER8) |  |
| 13 | A | `tests/test_loop_entry_replay.py` | pytest | 2 | `/tmp/cluster_progress.json` `:42`, `:152`, `:166` | red on main: E09, E28; 10 passed, 2 failed (item 17, VM101) | **VM101 only**, alone (timing) |
| 14 | A | `tests/test_loop_wiring.py` | pytest | 6 | none | 10 passed (item 17, VM101) | **VM101 only** (host-name check) |
| 15 | A | `tests/test_outcome_known_k125.py` | pytest | 1 | none | green (part a, SER8); `--only KB3` 1/1 (l109a, part b) | `OK_SELFTEST_DIR` under NEW |
| 16 | A | `tests/test_proof_select.py` | pytest | 1 | none | green (part a, SER8) | Also in C |
| 17 | A | `tests/test_s172_run4_routing_patch.py` | script | 1 | `/home/michael/distributed_prng_analysis/daily3.json` `:221`, `:225` | red on main: 25/26 (its fixture's `_StubDB` has no `select_step1_search`; part a SER8, same text on main) | Names the home tree's dataset file; not read here |
| 18 | A | `tests/test_selfplay_nn.py` | pytest | 5 | none | green (part a, SER8) |  |
| 19 | A | `tests/test_step0_switches_item6c.py` | script | 2 | `~/venvs/torch` `:8` | green (part a, SER8) |  |
| 20 | A | `tests/test_u5_grading_output.py` | pytest | 0 | none | 42 passed (builder lh07, `docs/drafts/m1_item7_fix3_20261224/READY_lh07.md:54`) | Not on part a's list (landed after it, `2de7765`); I found no run of it with item 25 |
| 21 | A | `tests/test_walk_forward_gate_blind.py` | pytest | 1 | `~/.cache/tfm_wf_gate_blind` `:22`; `/dev/shm` `:23`; `/dev/shm/tfm_wf_gate_blind_state`, `/tmp/tfm_wf_gate_blind_state` `:641`; `/tmp/tfm_wf_gate_blind_STOP` `:686` | green (part a, SER8) |  |
| 22 | A | `tests/test_watcher_b143_b144_proposal.py` | pytest | 0 | none | 3 passed (l109a, part b) |  |
| 23 | A | `tests/test_watcher_b143_b144.py` | pytest | 0 | none | 61 passed (l109a, part b) |  |
| 24 | A | `tests/test_watcher_dispatch_nollm_notify.py` | pytest | 0 | none | 35 passed (l109a, part b) | Also in B |
| 25 | A | `tests/test_watcher_followup_repairs.py` | script | 1 | `/tmp/agent_halt` `:20`, `:53`, `:535`, `:550` | 17/17 (l109a, part b) | Needs git history: a clone |
| 26 | A | `tests/test_watcher_halt_persistence.py` | pytest | 0 | `/tmp/agent_halt` `:598`; `/dev/shm` `:736` | 59 passed (l109a, part b; item 17, VM101) | Not on part a's list (landed after it, `8b4c015`) |
| 27 | A | `tests/test_watcher_loop_lane_a.py` | script | 1 | `/tmp/cluster_progress_loop.json` `:171`; `/tmp/cluster_progress.json`; `/home/michael/tfm_worktrees/_read/ATTACK_ITEM6_V2_20261130.md` `:1451`, `…_V3_…` `:1666` | green (part a, SER8) | Its two home paths are cited attack files |
| 28 | A | `tests/test_watcher_safety_repairs.py` | script | 1 | `/tmp/agent_halt` `:17`, `:50`, `:644`, `:665` | 21/21 (l109a, part b) | Needs git history: a clone. Not changed by part b |
| 29 | A | `tests/test_watcher_trigger_approval.py` | pytest | 0 | none | **232 passed** (builder cx-lm25 and l109a, `8b4c015` with part b) | CHANGED by the package. Compare with 232 passed, not with BASE (BASE has part a's file, 88 passed in item 17's VM101 run). Files under `tmp_path` |
| 30 | A | `test_phase_8_soak.py` | pytest | 0 | none | green (part a, SER8) | Repository root |
| 31 | A | `test_task_8_4.py` | script (no test functions, no main guard) | 0 | `~/distributed_prng_analysis` `:8` | green (part a, SER8) | Repository root; `:8` is its docstring's run line |
| 32 | B | `scripts/todo_landing_check.py` | script, `--base <base> --include-untracked` | — | — | passes on the staged tree (item 41) | Always NEW |
| 33 | B | `tests/test_why_report_flags.py` | pytest | 7 | `/tmp/agent_halt` `:1075`, `:1209` | 32 passed (l109a, part b) |  |
| 34 | B | `tests/test_switch_check.py` | pytest | 10 | `~/tfm_test_fixtures/switch_check` `:34`; `/var/tmp` `:13`, `:37`, `:42`; `/var/tmp/sc_fixture_x` `:559`; `~/distributed_prng_analysis` `:36`; `/dev/shm` `:13`, `:37`, `:42` | green (part a, SER8) | `E2E_SELFTEST_DIR` under the NEW copy |
| 35 | B | `tests/test_registry_repair.py` | pytest | 1 | `~/distributed_prng_analysis` `:33` | green (part a, SER8) |  |
| 36 | B | `tests/test_registry_ll_register.py` | pytest | 2 | none | red on main: `test_ll_argv_behaviour` (part a; item 41) |  |
| 37 | B | `tests/test_b39_s149_no_alias_write.py` | pytest | 1 | none | green (part a, SER8) |  |
| 38 | B | `tests/test_b106_finalizer_alias_guard.py` | pytest | 0 | none | green (part a, SER8) |  |
| 39 | B | `tests/test_step23_auto_proof.py` | pytest | 1 | `/dev/shm` `:24`, `:108`, `:218`, `:553`, `:567`, `:568` | 21 passed (item 41, VM101, `8b4c015`) | **VM101 only** (host name); red elsewhere |
| 40 | B | `tests/test_b107_trial_end_flush.py` | pytest | 0 | none | green (part a, SER8) |  |
| 41 | B | `tests/test_watcher_retries_zero_r18.py` | pytest | 0 | none | 32 passed (l109a, part b) |  |
| 42 | B | `tests/test_benching_switch.py` | pytest | 6 | none | green (part a, SER8) | Alone; needs a clone with history |
| 43 | B | `tests/test_r19_score_carryover.py` | pytest | 1 | none | green (part a, SER8) |  |
| 44 | B | `tests/test_walk_forward_gate_core.py` | pytest | 0 | `/tmp/gate_STOP` `:64` | green (part a, SER8) |  |
| 45 | C | `tests/attack_s387a/test_s387a_attacks.py` | pytest | 1 | `~/d` `:24`; `/tmp/x` `:60`, `:61` | green (part a, SER8) |  |
| 46 | C | `tests/test_b136_step5_all_families_failed.py` | pytest | 2 | none | 210 passed (item 17, VM101) |  |
| 47 | C | `tests/test_proof_select_measured.py` | pytest | 2 | `/tmp/input` `:124`, `:236` | green (part a, SER8) |  |
| 48 | C | `tests/test_s81b_stale_chunk_off.py` | script | 2 | `/dev/shm` `:36` | green (part a, SER8) | `--out <NEW>/logs/...`. Alone |
| 49 | C | `tests/test_selfplay_trend_record.py` | script | 1 | none | green (part a, SER8) |  |
| 50 | C | `tests/test_step3_stale_chunk_repro.py` | script | 2 | `/dev/shm` `:17`; `/dev/shm/prng/step3` `:47`; `/dev/shm/prng` `:589`, `:623`; `/home/michael/distributed_prng_analysis` `:81`, `:227`, `:234` | green (part a, SER8) | `--out logs/...` (relative). Alone |
| 51 | C | `tests/test_step6_open_items_h2_s5_a6.py` | pytest | 1 | none | green (part a, SER8) | Alone (LightGBM) |
| 52 | C | `tests/test_todo_landing_check.py` | pytest | 2 | none | 23 passed (item 41, VM101) | Always NEW |
| 53 | D | `tests/test_walk_forward_gate_apply.py` | pytest | 0 | `/var/tmp` `:9`, `:41`; `/var/tmp/other_ws` `:495`; `/tmp/agent_halt` `:48`, `:402`, `:404`, `:406`; `/tmp/STOP` `:178`; `/tmp/gate_state_x`, `/dev/shm/gs` `:177`; `/dev/shm` `:9`, `:176`; `~/venvs/torch/bin/python` `:13` | green (part a, SER8) | Loads `agents/watcher_dispatch.py` through the program only |
| 54 | D | `tests/test_walk_forward_gate_attack_apply.py` | pytest | 1 | `/var/tmp` `:6`, `:8`, `:41`; `/tmp/x` `:647`; `~/venvs/torch/bin/python` `:7` | green (part a, SER8) | Same |
| 55 | D | `tests/test_walk_forward_gate_e2e.py` | pytest | 1 | none | green (part a, SER8) | Same |
| 56 | D | `tests/test_walk_forward_gate_owner_s104a.py` | pytest | 0 | `/home/michael/tfm_gate_state` `:218`, `:222`, `:225`, `:227` | green (part a, SER8) | Same. Its R1 test asserts the committed `state_root` names that folder and that loading creates nothing (`:216-227`) |
| 57 | L | the relay's own test file in `tests/` (names `GEMINI_LEDGER`) | not read | — | not read | not read | **The lead decides.** The ledger changes by two lines, documents only. Item 41's and item 45's lists left the same line open; item 45's proof did not run it ("the owner's relay") |

## Files that are not run

- The three helper files of A (above): they are started by lines 9 and 13.
- `run_soak_c.sh`: a soak run of the cluster, not a test; it names `chapter_13_orchestrator.py` and must not be started by a proof.
- Part a's lines that name only paths part b does not change (`watcher_policies.json`, `docs/WATCHER_POLICIES_REFERENCE.md`, or part a's change to `tests/test_watcher_safety_repairs.py`): `tests/ch14_wave2_mutants.py`, `tests/s109b_watcher_fixes_mutants.py`, the three `test_attack_s4[567]8a_b143_b144.py` files, `test_flag_model_binding.py`, `test_g2_grade_scope_fix.py`, `test_hash_fields_b7_b9_b10_b11.py`, `test_ll8_attribution_cycle.py`, `test_watcher_b109_loopback.py`, `test_watcher_fixes_r14_r15_r17_b21.py`, `test_why_report_auto.py`, `test_why_report_runner.py`, `test_ch14_diag_*`, `test_c13_lineage_ll13.py`. They name no path this landing changes. The lead may add them.
- 41 further test files import the `agents` package in the same process (part a's count) and so load `agents/watcher_dispatch.py`; they name no changed path and start no program. The rule does not ask for them.
- The builder's `/tmp/lm25-evidence` (probes `bytes.py`, `test_race_l101a.py`) and l109a's probes: not in the repository.

## Known reds, to compare with BASE

- From earlier records on main: `test_grading_link.py` G61 (line 10); `test_registry_ll_register.py::test_ll_argv_behaviour` (line 36); `test_loop_entry_replay.py` E09 and E28 (line 13); `test_s172_run4_routing_patch.py` 25/26 (line 17). Red only when the setting or machine in the notes is missing: `test_c13_audit_result_g.py` GA2 (line 7), `test_step23_auto_proof.py` off VM101 (line 39); lines 25, 28 and 42 on a tree without git history.
- Line 29 is the package's file: compare with 232 passed.
- Part a's SER8 run also had `ch14_wave2_mutants` red (34 of 36 planted faults); it is not on this list.

Nothing here measures hit rate.
