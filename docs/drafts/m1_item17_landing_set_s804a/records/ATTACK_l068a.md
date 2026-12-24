# ATTACK l068a: item 17 (M1, row B140), first attack, on build l058a

Base: `496fa25` (first command printed it). The package was built on `231006a`; neither of its files changed on main in between, and it applies.
Result: **BREAK 0, GAP 8, NIT 5.** No memory stop. I wrote none of the package and changed none of it. Nothing here measures hit rate.

## Prior record

Searches, in this worktree: `grep -lE Q` over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`,
`docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, and `grep -rlE Q` over `docs/exchange`, with Q = `release_status|dataset_release|staged_label`,
`pending_root|bootstrap. line|withdrawn. line`, `B140`, `EXEC CMD`, `_reconcile_release_record`. Read: rows B140, B201 and B222; the package diff whole; its READY;
the build order; `BRIEF_DRAFT.md`; the parts of the two changed files, `scripts/stage_release.py` and REV9 that are cited below.

| Item | Label |
|---|---|
| The four line kinds stop every read | ALREADY RECORDED: row B222; closed by this package |
| Freeze log and errors of `miner/dataset_authority.py` name the version | ALREADY RECORDED: READY limit 1 |
| A bare digest before the first pin passes | ALREADY RECORDED: READY limit 4 |
| Limit 6, pending root and the release role | ALREADY RECORDED in READY; the design's own sentence on it is not quoted there (G6) |
| G1 to G5, G7, G8 | NEW: no hit in the searches |

Nothing here changes a ruling. Not searched: `logs/`, other machines, archives, the private repository.
**REV9 is not in the repository** (the order says it is; `git grep` finds only names of it). I read the copy in `~/l058a_inputs/rev9/`, sha256 `d249f7ed…`, the digest row C25 names.

## Findings

| # | Class | Finding | Shown by |
|---|---|---|---|
| G1 | GAP | **Main's own repair step can turn a good `bootstrap` line into one that stops every read.** `_reconcile_release_record` (`scripts/stage_release.py:519-531`) copies the last line of the current version and adds `phase: "released"`. On a `bootstrap` line that gives a line with both `kind` and `phase`, which this package chose to call damaged (`utils/dataset_release.py:540`). `--stage` then exits 0 and every later read is refused, for every role | `out/probe_writer_pkg.txt`, last block |
| G2 | GAP | 9 of my 24 planted faults are not caught (point 11). Among them: `pin` and `_freeze` no longer note the version, so its digest would be printed | `out/faults_*.txt` |
| G3 | GAP | Forms of the digest pass the last check even for a noted version: fewer than 8 digits, upper case, or glued to other hex digits. The code comment says "whole or in part"; READY names only limit 4. The value can be found from about 5 digits (REV9 5.8.1 speaks of a million pairs) | `out/probe_names.txt` |
| G4 | GAP | The size counts as the name (REV9 5.8.1 rule 1; brief A1). The last check does not look for it, and READY does not say so. No message of the loop carries a size today | same |
| G5 | GAP | Two more ways out are not in READY's limits. An error of `pool_contract.load_rows` (`pool_contract.py:896`) leaves the loop with the full path, if the file goes away after the freeze (by run). `agents/watcher_agent.py:3186` logs `EXEC CMD` with the history path at each step (by reading). Limit 1 names only `miner/dataset_authority.py` | same, last line |
| G6 | GAP | Limit 6 and the module text (`utils/dataset_release.py:27-29`) say rule 2b "names no exception". The design says more: "Rules 1, 2b and 5 bind them too" (REV9 1251-1252). The refusal is ordered, not open | point 4 |
| G7 | GAP | Once item 5's callers change, the two marked tests count as "unexpected success", and that **fails** the file until the mark is taken off. READY says only that they pass then | `out/probe_marked.txt` |
| G8 | GAP | The site test counts sites. A version added to the text of a site already listed as "cannot carry one" is not noticed. READY says the test makes the builder list each new message, which is true, and does not state this limit | same |
| N1 | NIT | "None of them raises": a path object whose `__fspath__` raises RuntimeError or MemoryError gets through `release_status`. The loop passes text only | `out/probe_query.txt` |
| N2 | NIT | A version noted as released and withdrawn later in the same process keeps its name until it is noted again. The design withdraws only waiting candidates | `out/probe_names.txt` |
| N3 | NIT | Limit 5 speaks of the digest the pointer declares. The query also says "released" for an **older** version while the current file is missing or altered, where the check refuses | `out/probe_query.txt` |
| N4 | NIT | `STREAM_OUTSIDE_WORKSPACE` now shows the label without the folder, though the folder is what is wrong | point 7 |
| N5 | NIT | A misspelt `kind` with an invisible or foreign letter beside `phase: released` is read as a plain release. The writer is our own program | `out/probe_query.txt` |

G1 is not a BREAK because no program writes `bootstrap` yet, the release tool refuses real roots today, and the failure refuses rather than admits.
It matters to whoever builds item 6: READY's line "reads go on, if the writer uses the fields of table 1" is not enough. In the design it can be reached when the first release stops after its `bootstrap` line and a stage follows.

## 1. The package against its order

| Point of the order | Result |
|---|---|
| `release_status` as in Interface 1; two files only; never "released" when it does not know | done; one odd argument raises (N1) |
| Reader learns the four kinds; `check_released` uses the same sets | done |
| Rules 2 and 2b word for word | done: 4,859 orders of the line kinds agree with the rules, written again by me |
| Table of field names, given or chosen | done; the clash with main's repair is not named (G1) |
| The two refusals show the label | done |
| Every other message; table with reasons | done for the file: 64 sites, 14 and 50, counted again |
| Replay unchanged; nothing asks about release | done |
| Loop still refuses every other mode | done |
| Only the named files changed | done: five files |
| Tests red before, green after | done: 12 of 12, 5 of 5 and 12 of 20 red on main; 35 green and 2 marked with the package |
| Off is off, shown by run | done |

## 2. Can an unreleased version still be named?

**Yes, in part.** Never as the plain name, file name or path in a printed line of the loop. These still get out:

| Way out | State |
|---|---|
| Freeze log and errors of the dataset code | stated, limit 1; the freeze log names it at every freeze |
| Bare digest before the version is noted (gate error, stray process with no readable context file) | stated, limit 4 |
| Digest shorter than 8 digits, upper case, glued | not stated (G3) |
| Error of `load_rows`; `EXEC CMD` log | not stated (G5) |

For G3 I found no route on main that makes such a text by itself: none of the step scripts I searched takes a digest as an argument, and upper case comes only from what the operator types. My cases use made-up texts.
READY's two tables: no site is missing, and no "cannot carry one" is wrong today. Two versions in one text, JSON, a command line and a name cut anywhere give the label.
The records with real values are inside the cycle folder, beside the pointer (`loop_snapshot_…`) or in `predictions/`, as REV9 5.8.1 rule 4 allows.

## 3. The query against the check

4,952 comparisons on made-up streams, plus 3 cases where the pointer or record changes between the two reads.
They disagree in **8**, all "query released, check refuses", and all because the current version file is missing, altered or misdescribed by its pointer. That is limit 5, with N3.
Never the other way round. No unsafe answer in the 3 moving cases. `strace` shows two opens per call, the pointer and the record, and nothing else (`out/strace_query.txt`).

## 4. The four kinds against the design

- Read as the design says: the words of the kinds (1182-1189), `placement` (2619), `completed` (2623), "whatever its phase" for `main` (1184), withdrawn refused under any name (1188).
- READY's own choices are not decided in REV9: the field name `kind`, `intent`, `record_count`, and "no `phase` on the other three". I found no line that sets them.
- **Limit 6.** REV9 1251-1252 binds rule 2b to the grader and release roles. So:
  - The usual first release is an append to L001 (REV9 1993). It has no `pending_root` line and is not touched.
  - If the first release is the person-made root L002 (row 10, line 1715), `check_released` with the release role refuses it until the pointer names it, which is what gate `G-PENDING-ROOT` asks (2724). The release can be made if item 6 reads the candidate by its own checks (2529-2533), as REV9 describes, and does not call `check_released` for it.
  - Open in the design: after the backlog branch closes, a root is released "otherwise as `--release`" (2437), which needs a grade, and the grader is bound by rule 2b too. That is for the lead; this package follows the text.

## 5. Lines main writes today

`scripts/stage_release.py` on practice roots: staged, crash before the move, crash after it, repair by `--release`, next stage. Every answer is the same on both trees. Only the `bootstrap` case differs, as it should, and leads to G1.

## 6 and 9. Replay and off

- `replay_equal.py`: 6 of 6 calls equal, all files equal. My `probe_replay.py`: 29 of 29 calls and 237 files equal (refusals, stray process, approval, reject, stopped cycle, crash and restart, version gap, changed snapshot, missing file).
- Six folders that are no replay workspace give the same text and exit code on both trees (`out/probe_off_*.txt`). The release module is not loaded in any of these runs.
- My comparison replaces times, digests, process ids and clock ticks by their order or a fixed word. My first version did not cover the ticks and showed a false difference.

## 7. What the operator sees

After a release both refusals give today's text. Before it, the label's time stamp leads to one file in the publication folder. For `STREAM_OUTSIDE_WORKSPACE` the folder is no longer shown (N4). In replay nothing is less clear than on main.

## 8. The two marked tests

Both fail for the reason READY gives: the names come from the dataset code. With a stand-in for item 5's change both succeed, and the file then fails until the marks go (G7).

## 10. Lines resting on the withdrawn test

None. The package adds no "counted test", "commitment", "independent schedule" or "governing commitment", and no "counted" at all.

## 11. Planted faults: 15 of 24 caught

| # | Fault | Caught by |
|---|---|---|
| 1 | digest hidden only from 13 digits on | `test_every_printed_line_passes_the_last_check` |
| 2 | digest hidden only from its first digit on | **not caught** |
| 3 | longer run holding the first 12 let through | **not caught** |
| 4 | a released name with the same stamp opens a cut name | **not caught** |
| 5 | a version no longer released stays in the released names | **not caught** |
| 6 | a released version keeps its digests hidden | `test_every_printed_line_passes_the_last_check` |
| 7 | the pointer's own digest is not noted at `pin` | **not caught** |
| 8 | `manifest_sha256` not noted | `test_every_printed_line_passes_the_last_check` |
| 9 | `pin` does not note the version (`:1600`) | **not caught** |
| 10 | `_freeze` does not note the version (`:1353`) | **not caught** |
| 11 | stray-process refusal does not read the context | `test_stray_process_line` |
| 12 | asks about the workspace, not the pointer's folder | `test_3_after_the_release_todays_text` |
| 13 | every mode but `real` counts as replay | **not caught** |
| 14 | last check without the workspace in `main_entry` | `test_every_printed_line_passes_the_last_check` |
| 15 | the differing fields are not named | **not caught** |
| 16 | missing record is an error | `test_pointer_target_is_released_and_only_two_files_are_opened` |
| 17 | `bootstrap` grants nothing | `test_bootstrap_line_releases_and_stops_nothing` |
| 18 | `phase` on a kind line let through | `test_damaged_kind_lines_stop_every_read` |
| 19 | pending root wins over released | `test_root_lines_by_placement_and_phase` |
| 20 | pointer wins over withdrawn | `test_withdrawn_wins_in_either_order` |
| 21 | damaged record gives "not released" | `test_damaged_record_is_unknown_for_every_digest` |
| 22 | upper-case digest accepted | `test_bad_arguments_are_unknown_and_open_nothing` |
| 23 | look-alike check knows only `kind` | `test_damaged_kind_lines_stop_every_read` |
| 24 | withdrawn file given to the grader | `test_withdrawn_wins_over_every_release_under_any_name` |

All 9 faults of the release module are caught. All 9 misses are in the loop.

## 12. READY's sentences, and what is left

True as worded, where I checked, except: "never raises" (N1); limit 1, which leaves out G5; limit 6 (G6); "Reads go on … if the writer uses the fields of table 1" (G1).
Not checked: READY's own 16 faults and its memory figure.

Left, on this base with the package applied:
- `utils/dataset_release.py:540` with `scripts/stage_release.py:526-530`: the repair of a `bootstrap` line (G1).
- `agents/watcher_loop.py:529`, `:594`: short, upper-case and glued digests (G3).
- `agents/watcher_loop.py:1353`, `:1600`, `:533`, `:556`, `:588`: lines no test holds (G2).
- `utils/dataset_release.py:27-29`: the sentence on rule 2b (G6).
- `pool_contract.py:896`, `agents/watcher_agent.py:3186`: name the version outside the last check (G5).
- `tests/test_b140_loop_staged_name.py:389`, `:406`: marks to take off with item 5's callers (G7).

## 13. The smallest part that does the job

| Hunk | Needed | Why |
|---|---|---|
| `ReleaseStatus`, `release_status`, `_status_in_record` | yes | the yes, no or unknown answer, and one rule for both functions |
| Reader: the four kinds, `_ReleaseRecord` | yes | reads go on after the first release line |
| Reader: `phase` on `bootstrap`, `pending_root`, `withdrawn` is damaged | **no** | chosen here, not in the design; it causes G1 |
| Reader: look-alike check | no for the requirement | it keeps a misspelt `withdrawn` from being read as a release |
| `check_released` step 7 | yes | rule 2b |
| `is_replay`, `version_released`, `shown_version` | yes | the label, and replay untouched |
| `note_version`, `note_block`, the two sets | yes | without them a digest cannot be hidden, nor a released name shown |
| `shown_text` at `print` and `out` | yes | gate errors and typed arguments pass there |
| `snapshot_changed_text` | yes; the label alone would be shorter | today's text after a release needs the rest |
| Stray-process hunk | yes | a real command line names the file |
| `note_block` in `pin` and `_freeze` | yes for digests in later errors | no test holds either (G2) |
| Tests and module text | yes | with G6 corrected |

## How it was run

- **Inputs:** `sha256sum -c --quiet SHA256SUMS_lead`: no error. **Trees:** two `git archive HEAD` trees (without `docs/exchange`) in `/var/tmp/l068a_scratch`, one with the package. `git apply --check` printed nothing there; `patch` put it on, and all five files have READY's digests.
- **Suites, same result on both trees:** `test_watcher_loop_lane_a.py` 30 pass (29, and G21 run alone with read-only git data); `test_walk_forward_gate_loop_hook.py` 17; `test_walk_forward_gate_apply.py` 77 and 1 skipped; `test_dataset_histories.py` 60; `test_b179_no_final_before_target.py` and `test_attack_s519a.py` exit 0; `test_stage_release_k3.py` 13 of 13 gates, its control needs git history and failed on both; the 13 `test_walk_forward_gate_blind.py` cases that build the loop's workspace, and the one `test_step3_history_guard.py` case that calls the loop. Highest peak seen: 549 MB.
- **Fixed paths:** a `git archive` tree holds no dataset, pointer, record or ledger. `test_dataset_release.py:102-140` refuses paths outside its temporary folder; the two new files use `tempfile`. The others write where `WL_SELFTEST_DIR` (`test_watcher_loop_lane_a.py:50`), `U3_TEST_TMP` (`test_walk_forward_gate_loop_hook.py:30`, `test_walk_forward_gate_apply.py:41`), `K3_SELFTEST_DIR` (`test_stage_release_k3.py:71`), `WF_GATE_BLIND_ROOT` (`test_walk_forward_gate_blind.py:52`) or `TMPDIR` point, all set to my scratch folder. The `/home/michael` hits in lane A (1451, 1666) are comments.
- **Not run:** the rest of the blind and Step 3 suites, `test_why_report_flags.py`, `test_proof_select.py`, `test_watcher_b109_loopback.py` (they only name the loop, or are slow); `test_loop_entry_replay.py`, `test_b136_step5_all_families_failed.py` (real steps); `test_b183_ledger_header.py`, `test_discovery_boundary.py`, `test_grading_link.py`, `test_ll6_inference_bundle.py` (READY and the build order bar them on this machine).
- **A slip.** One command passed the tool's 120-second limit and was moved to the background for its last seconds: a wrong selector had started the whole blind suite. I waited until it had ended. File times show no two test processes at once.
- **Cleaned up:** `/var/tmp/l068a_scratch` (both trees and all scratch) is removed; no process is left. The scripts in `probes/` name that folder and need it made again to run.
