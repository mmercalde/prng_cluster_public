# B209 landing: targeted proof list (s765a)

Base: 16b1e35c5f96b47183c636a2ac045a73233a0820. **27 lines. Not run here**: s765a runs no test. The proof is the finisher's. Rule: `CLAUDE.md` proof routine item 1, NEW only, one form per file (pytest where pytest collects something, else the script form). BASE results must be those of `16b1e35` (or of a docs-only commit after it; proof routine item 2).

**No test has run on a base after `6f70b93`** (l062a). This proof is the first run of the package on `16b1e35`.

Changed paths: `utils/owner_notice.py`, `tests/test_owner_notice.py`, `tests/test_owner_notice_attack_s572a.py`, `tests/test_owner_notice_attack_s581a.py`, `tests/test_owner_notice_b209.py` (new), and `docs/TODO_CONSOLIDATED.md`.

## How the list was made (on a `git archive 16b1e35` tree with the package applied)

- **A**, every test file that imports or names a changed code path: `/bin/grep -rlE 'utils/owner_notice|utils\.owner_notice|utils import owner_notice|import owner_notice|test_owner_notice' --include='*.py' --include='*.sh' .`. 6 hits; kept the 4 under `tests/`. Left out: `docs/drafts/fetch_transport_20261222/tests_s597a.py` and `docs/drafts/nw_landing_set_20261223/run_nw_proof.sh` (drafts, not test files of the repository; the second pins older hashes of these files). The lead decides.
- **B**, `docs/PROOF_CORE_LIST.md`: 14 entries; none is in A or C.
- **C**, because the to-do changes, every test file that names `TODO_CONSOLIDATED` or `todo_landing_check`: 9 (same grep, both names, kept to `tests/` and root `test_*.py`). Seven of them name it only in a docstring or comment; kept by the rule's letter, as the item 25 set did. The lead decides.
- **D**, existing end-to-end tests that reach `utils/owner_notice.py` through a program they start: **none.** No program on main imports the module (`git grep -nE 'utils\.owner_notice|utils import owner_notice|owner_notice\.py|import owner_notice' HEAD -- '*.py' '*.sh'`: only its own test files and two drafts). `pool_contract.py`'s `append_owner_notice`, `owner_notice_for_grade` and `read_owner_notice_keys` are its own v1 writer, not this module; the tests that use them (`tests/test_seal_damaged_b133.py`, `tests/test_lost_receipt_b193.py` and others) do not reach the changed file.
- `tests/test_beta_relay.py` and `tests/test_gemini_relay.py` fall in none of A to D by these greps. If the lead adds either, it is named here and run by the finisher; an agent does not run it.
- `land_defaults`: not run. Step 5 and the landing path do not change.
- Forms are by reading (a file with `def test_` is pytest; otherwise the script form). Counts other than the package's own are not given.

## Machines (`CLAUDE.md` section 3a)

- Any line may run on VM101, the Kamrui (`systemd-run --user --scope -p MemoryMax=4G`, at most four test jobs, 6 GB available at start) or SER8 (fresh clone under `~/tfm_proofs/`, `capjob.sh`, 6 GB cap, two jobs, never two training suites together), except as marked.
- **Needs git history** (a clone, not an archive tree): `scripts/todo_landing_check.py` (run from the repo root after both diffs are applied, `--base 16b1e35`, or the commit landed on), `tests/test_todo_landing_check.py`, `tests/test_benching_switch.py`. These always run in NEW (proof routine item 2).
- Peaks measured: the four package files, at most 110 MB (l062a, `records/l062a_attack2/out/suites_summary.txt`). Others not measured here. A file killed at the limit on the Kamrui is told to the owner at once and may be rerun on VM101 alone.
- No line needs a GPU. Run with `CUDA_VISIBLE_DEVICES=`.
- `tests/test_owner_notice_b209.py` sets `RLIMIT_FSIZE` and starts low-memory child processes of its own; it runs alone in its scope, as every file does under the one-test-process rule.
- Run every file in a full tree: l062a saw four reds in a Codex run whose trees held only ten files, on main as well as with the package (not traced).

| # | Group | File | Form | Expected with the package |
|---|---|---|---|---|
| 1 | A | `tests/test_owner_notice.py` | pytest | 23 pass |
| 2 | A | `tests/test_owner_notice_attack_s572a.py` | pytest | 18 pass and 1 expected failure (F9, `:228`); 1 skip on a disk that does not reuse file numbers (`:151`) |
| 3 | A | `tests/test_owner_notice_attack_s581a.py` | pytest | 19 pass and 2 expected failures (A2 `:115`, A4 `:158`) |
| 4 | A | `tests/test_owner_notice_b209.py` | pytest | 11 pass; new, no BASE result (red on main's module, as it should be) |
| 5 | C | `tests/attack_s387a/test_s387a_attacks.py` | pytest | |
| 6 | C | `tests/test_b136_step5_all_families_failed.py` | pytest | |
| 7 | C | `tests/test_proof_select_measured.py` | pytest | |
| 8 | C | `tests/test_proof_select.py` | pytest | |
| 9 | C | `tests/test_s81b_stale_chunk_off.py` | script | no `def test_` |
| 10 | C | `tests/test_selfplay_trend_record.py` | script | no `def test_` |
| 11 | C | `tests/test_step3_stale_chunk_repro.py` | script | no `def test_` |
| 12 | C | `tests/test_step6_open_items_h2_s5_a6.py` | pytest | |
| 13 | C | `tests/test_todo_landing_check.py` | pytest | git history |
| 14 | B | `scripts/todo_landing_check.py` | script | git history; expected: pass, one NOTE for row B209 ("this commit") |
| 15 | B | `tests/test_why_report_flags.py` | pytest | |
| 16 | B | `tests/test_switch_check.py` | pytest | |
| 17 | B | `tests/test_registry_repair.py` | pytest | |
| 18 | B | `tests/test_registry_ll_register.py` | pytest | |
| 19 | B | `tests/test_b39_s149_no_alias_write.py` | pytest | |
| 20 | B | `tests/test_b106_finalizer_alias_guard.py` | pytest | |
| 21 | B | `tests/test_b107_trial_end_flush.py` | pytest | |
| 22 | B | `tests/test_step23_auto_proof.py` | pytest | |
| 23 | B | `tests/test_watcher_dispatch_nollm_notify.py` | pytest | |
| 24 | B | `tests/test_watcher_retries_zero_r18.py` | pytest | |
| 25 | B | `tests/test_benching_switch.py` | pytest | git history |
| 26 | B | `tests/test_r19_score_carryover.py` | pytest | |
| 27 | B | `tests/test_walk_forward_gate_core.py` | pytest | |

Core-list forms are as `docs/PROOF_CORE_LIST.md` gives them (pytest with `-p no:cacheprovider --basetemp=<copy>/data/pt_<suite>`); not re-read file by file here.

**The three expected failures** (F9, A2, A4) are pinned stated limits, the same on BASE and NEW. They are not reds and need no exception in the comparison. If one of them passes, that is a change to report, not a pass.
