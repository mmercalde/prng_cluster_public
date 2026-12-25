# M1 item 6 landing: targeted proof list (s816a)

Base: `7569cf9`.

**Not run here.** s816a ran no test and no program of the repository; the proof belongs to the finisher. The rule is `CLAUDE.md` proof routine item 1:
- run in NEW only, with one form per file (pytest where pytest collects something, else the script form), using every core;
- BASE is main's cache for `7569cf9`, or for a docs-only commit after it (item 2);
- a NEW red that is not in that cache is rerun alone in both.

`land_defaults` is not run, because neither Step 5 nor the landing path changes.

**No test has run on `7569cf9`** with this package. l120a ran its files on `a2341e6`. None of the nine package paths changed between `a2341e6` and `7569cf9`. The test files that changed in between are `tests/attack_s440a/test_s440a_f2_attack2.py`, `tests/test_b181_dataset_single_read.py` and `tests/test_f2_r3_lookup.py`, all three from item 9. None of them is on this list.

**What the commit changes:** the nine package files, `docs/TODO_CONSOLIDATED.md`, and new documents under `docs/drafts/`.

## How the list was made (on a `git archive 7569cf9` tree with the package applied)

- **A**, the package's own test files and its helper.
- **P**, every test file that imports or names a changed path or a changed test helper. I made it with `/bin/grep -rlE 'stage_release|daily3_scraper|owner_notice|scraper_guards|scraper_u4_mutants|test_stage_release_u3|test_scraper_u4|test_owner_notice_b209|test_dataset_release' --include=*.py --include=*.sh .` and kept test files only. That gave 31 files; 5 of them are A.
- **R**, two files that READY_l120a ran although P's search does not find them: `test_b140_loop_staged_name.py` and `test_dataset_histories.py`. The finisher may cut them.
- **C**, every test file that names `TODO_CONSOLIDATED`, because the to-do changes. I made it with `/bin/grep -rlE 'TODO_CONSOLIDATED' --include=*.py --include=*.sh .`. Of the hits I kept `scripts/todo_landing_check.py` and the test files. The proof runners of earlier landing sets under `docs/drafts/`, and `utils/discovery_boundary.py` and `utils/rule_a_cap.py`, are not test files.
- **K**, the 14 lines of `docs/PROOF_CORE_LIST.md:15-28`.
- **Columns.** My own per-file scan of form, git use and fixed paths was refused by auto mode, and I did not do it another way. So the form and the fixed paths come from the records only: READY_l120a ("Tests", "Fixed paths"), the model `PROOF_LIST_i50.md`, and the files I read for the two marked ones. "not read" means no record gives it.
- **Last result**: READY_l120a ("READY"), `ATTACK_l094a.md`, `ATTACK_l103a.md`.

## Machines (`CLAUDE.md` section 3a)

- **VM101 only:** `tests/test_step23_auto_proof.py` (K; it checks the host name, model line).
- Every other file may run on VM101, on the Kamrui or on SER8:
  - the Kamrui: `MemoryMax=4G`, `MemorySwapMax=0`, at most six jobs, 8 GB available at the start;
  - SER8: a fresh clone under `~/tfm_proofs/`, `capjob.sh`, 6 GB cap, two jobs.
- **Highest memory:** 205 MB, for any file l120a ran (READY_l120a, "Highest memory"). No other record gives a peak.
- No line needs a GPU. Run with `CUDA_VISIBLE_DEVICES=`.
- `test_scraper_u4.py` ran past two minutes once on disk (READY_l120a, "One slip"). Give it its own lane with a long time limit.

## The list

| # | Group | File | Form | Fixed paths (records) | Last result | Known red on main |
|---|---|---|---|---|---|---|
| 1 | A | `tests/test_stage_release_u3.py` | pytest | none; `tmp_path` (class `World`) | READY 305 pass | new tests: compare with 305 passed, not BASE |
| 2 | A | `tests/test_scraper_u4.py` | pytest | `:191` under a temp folder | READY 161 pass | — |
| 2b | A | `tests/scraper_u4_mutants.py` (the scraper's fault list) | script, `python3 tests/scraper_u4_mutants.py --tree <a throw-away git archive tree>` (`:2-4`); it has no `def test_` | it changes files of the tree it is given and puts them back | READY 173 of 173 | — . Only on its own throw-away tree, never in a lane's proof clone |
| 3 | A | `tests/test_owner_notice_b209.py` | pytest | `:231` under a temp folder | READY 12 pass | — |
| 4 | A, marked | `tests/test_dataset_release.py` | pytest | `:105` under a temp folder | READY 46 pass (scratch tree) | — . See "Marked" |
| 5 | P | `tests/test_owner_notice.py` | pytest | `:406` | READY 23 pass | — |
| 6 | P | `tests/test_owner_notice_attack_s572a.py` | pytest | `:93` | READY 17 pass, 1 skipped, 1 expected failure | — |
| 7 | P | `tests/test_owner_notice_attack_s581a.py` | pytest | `:45` | READY 19 pass, 2 expected failures | — |
| 8 | P | `tests/test_release_status.py` | pytest | `:48` (from l094a) | READY 13 pass | — |
| 9 | P | `tests/test_stage_release_k3.py` | script (13 gates) | `K3_SELFTEST_DIR` (`:71`), default under `<repo>/data/` | READY 13 of 13 | **The control KX0 fails against its default `2eb65de`** (recorded; Beta R1 "Verification": that module lacks `key_grade_lines`). Run with `K3_BASELINE_REV=cbe9799` (`:70`); it needs git history |
| 10 | P | `tests/test_seal_damaged_b133.py` | not read (READY: "56 of 56") | `:104` | READY 56 of 56 | — |
| 11 | P, marked | `tests/test_practice_streams.py` | script (`--only NAME`, `:20`) | `PRACTICE_SELFTEST_DIR`, default a temp folder under `<repo>/data/` (`:22`, `:49-58`) | READY exit 1: its two git-history checks fail in a scratch tree, as in l100a and l103a | the same two in a tree without history. See "Marked" |
| 12 | P | `tests/test_attack_s474a.py` | not read | imports `test_seal_damaged_b133.py` (`:104`) | READY 11 pass | 7 expected failures and 1 skip across lines 12-18 (READY) |
| 13 | P | `tests/test_attack_s490a.py` | not read | as line 12 | READY 4 | as line 12 |
| 14 | P | `tests/test_attack_s495a.py` | not read | as line 12 | READY 6 | as line 12 |
| 15 | P | `tests/test_attack_s503a.py` | not read | as line 12 | READY 7 | as line 12 |
| 16 | P | `tests/test_attack_s514a.py` | not read | as line 12 | READY 14 | as line 12 |
| 17 | P | `tests/test_attack_s519a.py` | not read | as line 12 | READY 7 | as line 12 |
| 18 | P | `tests/test_lost_receipt_b193.py` | not read | as line 12 | READY 14 | as line 12 |
| 19 | P | `tests/test_b183_reader_survey.py` | not read | READY: no `/home/michael`, temp folders | READY 16 | 7 expected failures across lines 19-25 (READY) |
| 20 | P | `tests/test_b189_attack_s529a.py` | not read | as line 19 | READY 57 | as line 19 |
| 21 | P | `tests/test_b189_stream_id_newline.py` | not read | as line 19 | READY 13 | as line 19 |
| 22 | P | `tests/test_k3_lineage_ascii_digits.py` | not read | READY: names none | READY 124 | as line 19 |
| 23 | P | `tests/test_k3_lineage_ascii_digits_s485a.py` | not read | as line 19 | READY 24 | as line 19 |
| 24 | P | `tests/test_staged_label_attack_s526a.py` | not read | as line 19 | READY 17 | as line 19 |
| 25 | P | `tests/test_u1_attack_s476a.py` | not read | as line 19 | READY 113 | as line 19 |
| 26 | P | `tests/attack_s439a/test_attack_s439a.py` | not read | not read | not in any record given | — |
| 27 | P | `tests/attack_s445a/test_attack_s445a.py` | not read | not read | not in any record given | — |
| 28 | P | `tests/test_b179_no_final_before_target.py` | not read | not read | **not run by l120a** (READY "Not run") | — |
| 29 | P, K | `tests/test_walk_forward_gate_core.py` | pytest (27, model) | `/tmp/gate_STOP` `:64` (model) | **not run by l120a** | — |
| 30 | P, C | `tests/test_proof_select_measured.py` | not read | not read | not in any record given | — |
| 31 | R | `tests/test_dataset_histories.py` | not read | `:6` (READY) | READY 60 pass | — |
| 32 | R | `tests/test_b140_loop_staged_name.py` | pytest (35) | `:69` (READY) | READY 35 pass | Item 27 changes this file (+91/−4). If item 27 lands first, compare with its own count (38, item 27's request `:186`) |
| 33 | C | `scripts/todo_landing_check.py` | script | — | not run | always NEW (rule item 2). It fails C3 in a tree without git history, so run it in a clone with history |
| 34 | C | `tests/test_todo_landing_check.py` | not read | not read | not run | needs history (as line 33) |
| 35 | C | `tests/test_proof_select.py` | not read | not read | not run | — |
| 36 | C | `tests/test_b136_step5_all_families_failed.py` | not read | not read | not run | — |
| 37 | C | `tests/test_s81b_stale_chunk_off.py` | not read | `--out` under the copy's `logs/` | not run | — |
| 38 | C | `tests/test_selfplay_trend_record.py` | not read | not read | not run | — |
| 39 | C | `tests/test_step3_stale_chunk_repro.py` | not read | `--out` under the copy's `logs/` | not run | — |
| 40 | C | `tests/test_step6_open_items_h2_s5_a6.py` | pytest (7, model) | `WORK` in the copy | not run | LightGBM: run it alone |
| 41-54 | K | `docs/PROOF_CORE_LIST.md:15-28`: `scripts/todo_landing_check.py` (= line 33), `test_why_report_flags.py`, `test_switch_check.py`, `test_registry_repair.py`, `test_registry_ll_register.py`, `test_b39_s149_no_alias_write.py`, `test_b106_finalizer_alias_guard.py`, `test_b107_trial_end_flush.py`, `test_step23_auto_proof.py` (VM101 only), `test_watcher_dispatch_nollm_notify.py`, `test_watcher_retries_zero_r18.py`, `test_benching_switch.py`, `test_r19_score_carryover.py`, `test_walk_forward_gate_core.py` (= line 29) | as on the core list | as on the core list | not run | **`test_registry_ll_register.py::test_ll_argv_behaviour`** red on main (item 50's list, line 22; item 41's list) |

**Count: 53 distinct files.** That is the 41 lines above (1 to 40 and 2b) plus the 14 core entries, of which 2 are already lines 33 and 29. In P's search, `tests/scraper_u4_mutants.py` names only itself; no test file imports it.

## Marked for the finisher

- **`tests/test_dataset_release.py` (line 4, changed by the package).**
  - Run it in a scratch tree, for example a `git archive` tree of the landing commit or a fresh clone. It needs no git history: it calls no `git`.
  - Its tests write only into temporary folders (`_SANDBOX`, `:75`, `:105-106`).
  - One test runs a child Python with `cwd` at the tree's root (`:448-456`). That child fails if importing `utils.dataset_release` opens any `daily3*.json`, `release_record.jsonl`, or a file under `data/` or `predictions/` of that tree. A scratch tree with no such files is therefore the clean place.
  - It uses made-up files only. It needs no `K3_BASELINE_REV`.
- **`tests/test_practice_streams.py` (line 11, named: it reads `scripts/stage_release.py`'s text, `:804`).**
  - Run it in a clone with git history (`git clone --shared` of main by the finisher), not in a `git archive` tree.
  - Its gate `test_default_path_unchanged` needs the revision `PRACTICE_PRISTINE_REV`, default `f66b534` (`:836`, `:875`).
  - A second gate writes tree objects through git alternates in a scratch object folder under `WORK` (`:851-860`).
  - Set `PRACTICE_SELFTEST_DIR` to a folder under that clone's `data/` (`:22`).
  - It uses made-up streams only. It needs no `K3_BASELINE_REV`.
  - In a tree without history its two git checks fail: this is the exit 1 of READY_l120a, l100a and l103a.
- **`tests/test_stage_release_k3.py` (line 9).** Run it with `K3_BASELINE_REV=cbe9799`, in a clone with history, and with `K3_SELFTEST_DIR` under that clone.

## Not run plainly, with the reason

| File | Reason |
|---|---|
| `tests/test_preflight_cleanup_r1_fixes.py` | Its made-up `ssh` runs `rm -rf ~/.cache/hip_*` and `/tmp/rocm_*` on the local machine. Run it, if at all, only under a separate home folder. It names no path of this package |
| `tests/test_gemini_relay.py` | It drives the Gemini relay script. Relay commands are refused in agent sessions under auto mode, and a relay is run only with Michael's yes for that item. It names no path of this package |
| `tests/test_ll_feature_settings.py` | Its default input is a real data file, `Path.home()/skipsw_run_thr3030/daily3.json` (`:47`; item 50's list, line 18). It names no path of this package |
| `scripts/diagnostics/e2e_walk_forward_selftest.py` | It leaves files under `data/`, and it needs its W and G sections as two lanes in their own clones (`--g-workers 4`). Parallel runs load the machine heavily (LightGBM takes every core). It names no path of this package |

Nothing here measures hit rate.
