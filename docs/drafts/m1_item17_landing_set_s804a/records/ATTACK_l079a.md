# ATTACK l079a: item 17 (M1, row B140), delta attack on fix round 1 (l072a, l077a)

Base: `d563a51` (first command printed it). READY's base is `1965846e4`; outside `docs/` only `CLAUDE.md` changed since.
Result: **BREAK 0, GAP 4, NIT 4.** Ready for Beta: **yes**, with the four gaps named to Beta. No memory stop. I wrote none of the package and changed none of it. Nothing here measures hit rate.

## Prior record

Searches, in this worktree: `grep -lE Q` over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (requests included), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`,
`docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, and `grep -rlE Q docs/exchange`, with
Q = `release_status|dataset_release|staged_label|pending_root|_reconcile_release_record|DATASET_UNREADABLE|EXEC CMD`.
Hits read: rows B140, B201 (in part) and B222. The other hits (`LEADS.md`, two Chapter 6 files, one Chapter 7 file, one Chapter 12 file, eight exchange files) were found and not opened.
Also read: the package diff whole, READY whole, ATTACK_l068a whole, the parts of the code cited below.

| Item | Label |
|---|---|
| G1 to G8, N1 to N5 | ALREADY RECORDED: ATTACK_l068a |
| `EXEC CMD` and the freeze log name the version | ALREADY RECORDED: READY limits 1 and 2 |
| D1 to D8 below | NEW |

Nothing here changes a ruling. Not searched: `logs/`, other machines, archives, the private repository.
REV9 is not in the repository. Besides the quotes I was given I read parts of the copy in `~/l058a_inputs/rev9/` (sha256 `d249f7ed…`), which is outside my inputs: lines 1178-1192, 2432-2440, 2598-2660 and search hits.

## Findings

| # | Class | Finding | Shown by |
|---|---|---|---|
| D1 | GAP | **Limit 17 misses one way to stop all reads, and table 1 points towards it.** If a `root` line is written after the `releasing` line, a crash behind the pointer move leaves it last, and main's repair then makes a line that stops every read. Table 1 accepts `root` + `completed` + `main` and calls `intent` the form "written before completion". A builder can read that as "write `completed` after the move". Limit 17 names only a move without a `releasing` line and a root made of the current version's own bytes. In the design's order no crash does this | `out/probe_repair_crash.txt`, last block |
| D2 | GAP | **Limits 1 and 2 are not the whole list for real mode.** The loop starts Steps 3, 5 and 6; two more ways out are below (section 8). By reading only | section 8 |
| D3 | GAP | "One word part of 5 is left in the loop's fixed words" is not true. `readback` holds `eadbac`; the loop prints it in the stop reasons `gate_readback_mismatch` and `gate_generation_readback_failed` (`agents/watcher_loop.py:2002, 2018`). A digest that holds `eadba` or `adbac` (`eadba` planted here) damages the line: `STOPPED gate_rVERSION_NAME_WITHHELDk_mismatch`. The cycle record keeps the right word | `out/probe_forms.txt`, `out/words.txt` |
| D4 | GAP | 4 of my 26 new planted faults are not caught (section 12) | `out/faults_*.txt` |
| D5 | NIT | A noted digest passes when written as base64, as a decimal number or backwards. READY states only short parts. I found no code that writes one so | `out/probe_forms.txt` |
| D6 | NIT | A version noted while unreleased and released later in the same process stays hidden until it is noted again. Limit 11 states only the other direction. It errs towards hiding | same |
| D7 | NIT | Gate decision ids hold 24 hex digits. About 1 in 1,100 shares 5 digits with one withheld digest and would be shown damaged. READY names numbers and released digests, not these | same |
| D8 | NIT | READY's proof that a root becomes current only behind a `releasing` line quotes "as `--release`" and leaves out the row's other branch, "as `--release --backlog`" (REV9 2437). That branch writes "same" (2435), so the conclusion holds | reading |

## 1 and 2. The earlier findings again

| # | State | By which run |
|---|---|---|
| G1 | fixed for `bootstrap`; the other kinds stated, not fully (D1) | `old_probe_writer_pkg.txt`, `probe_repair_*.txt` |
| G2 | fixed: 9 of 9 old faults caught | `faults_1.txt`, 1 to 9 |
| G3 | fixed from 5 digits on, in capitals and glued; the rest stated | `old_probe_names.txt`, `probe_forms.txt` |
| G4 | stated, limit 6 | same |
| G5 | `load_rows` fixed; `EXEC CMD` stated | `probe_cand.txt` |
| G6 | fixed: the design's sentence is quoted | reading |
| G7, G8 | stated, limits 3 and 10; behaviour as before | `old_probe_marked.txt` |
| N1 | fixed | `old_probe_query.txt` |
| N2, N3, N4, N5 | stated, limits 11, 8, 12, 13; behaviour as before | same, `old_probe_names.txt` |

- `probe_names.py`: 22 of 61 cases name something, the same 22 READY describes.
- `probe_query.py`: 4,955 cases, 8 disagreements, all "query released, check refuses", all limit 8. Unsafe answers: 0.
- `probe_off.py` and both replay probes: equal on both trees.
- l068a's own `faults.py` was not run as it stands: some of its texts no longer exist. Its nine misses are planted in today's words.

## 3. The repair step on `bootstrap` lines

Main's own `_reconcile_release_record` and `_append_line`, on made-up records:

- **Orders:** 3,284 orders of up to four line kinds, 2,700 of them with a `bootstrap` line. Where the last line was `bootstrap`, `releasing` or `released`, reads never stopped after the repair.
- **Crash at every byte** of the repair's write, for `bootstrap` alone, first, last, twice, followed or preceded by `releasing`, torn and closed: 6,210 checks (the cut file, the next repair, the next append), none different.
- **Released wrongly:** never. No other digest gained a release, and withdrawn always won. In 31 orders ending in `releasing`, the version counts as released after the repair where the record alone did not say so. That is the current version, so it is right, and main does the same.

## 4. The copied `root`, `pending_root` and `withdrawn` lines

"Not by the design" holds after a crash between any two writes in the design's order (`pending_root`, `root`, `releasing`, pointer, `released`), with either `root` phase, and in a retry.
It fails in these orders: a `root` line after `releasing`; a `completed` line after the move; no `releasing` line. Item 6's change of the step closes all of them.
So limit 17 is true, but the builder of item 6 can miss the most natural of the three (D1).

## 5. Names and digests

- 46 forms through 14 of the 15 sites, noted and not noted: 1,288 cases. The 15th site (`STREAM_OUTSIDE_WORKSPACE`) was run once with a real path.
- **Noted:** no name, and no 5 digits in a row, came out of any site. **Not noted:** bare digests pass at 9 sites, as limit 4 states.
- Digits split by other characters pass, as stated ("with other characters between"). See D5 for the rest.
- Ordinary text: D3 and D7. Years, time stamps, cycle ids and labels stay whole.

## 6. The new refusal (G5)

Whole runs through `main_entry` with an unreleased candidate, the mode changed in memory, and stand-ins for Step 6 and Chapter 13:

- Missing file, no permission, wrong form, cut file, bytes that are no text, `MemoryError`, `KeyError` with the path: exit 2, `DATASET_UNREADABLE`, the label or no name, nothing sealed.
- The restart marks the open cycle `ABANDONED_BEFORE_GRADE`, starts a new one and completes it. No draw is lost, also in a second cycle and after two failures in a row.
- After the failure and after the restart, cycle states and seal counts are the same as on main (compared in `probe_real_*.txt`, not file by file). Replay raises today's error on both trees.

## 7 and 10. Replay and off

- `replay_equal.py`, `probe_replay.py` and my own `probe_replay_own.py` (24 calls, 340 files: broken version files, two rounds, both history modes, gate settings, bad fixture, foreign binding, broken pointers): byte for byte equal on both trees, after the probes' replacement of changing tokens.
- The release module is not loaded in any of them.
- Folders that are no replay workspace: same text and exit code. Without `--loop` the package's code is not entered; lane A's default-parity gate G21 passes on both trees.
- My log captures came back empty, so they are no evidence about the freeze log. Limit 1 is confirmed by `old_probe_marked.txt`.

## 8. Ready for real mode?

Not by this package alone; limits 1 and 2 must close first, as READY says. By reading, these also carry the version's name or digest (D2):

| Line | What gets out |
|---|---|
| `agents/watcher_agent.py:3872`, and `:3204` | WATCHER prints every line of a step, and logs its error lines again. Step 6 opens the version file by its path (`_read_json_hashed(args.lottery_history)`, `prediction_generator.py:1387`), so a missing or broken file sends an error with the full path to the terminal and the log |
| `pool_contract.py:544-545` | an owner notice holds `grading_version_id` and `grading_dataset_sha256` in its record; its message text does not |

- Whether a notice's record may keep the real value is for the lead: REV9 5.8.1 rule 4, as the package quotes it, speaks of the cycle folder.
- Chapter 13's own errors go to `c13_stdout.log` in the cycle folder. With pinned histories, Step 3 gets files of the cycle folder, whose names hold no digest.
- `:3182` logs a whole command too, but only for Step 2, which the loop does not start. Step 1's prints are not reached either.

## 9 and 13. READY's sentences

True as worded where I checked, except: "One word part of 5 is left" (D3); limit 17 is true but incomplete (D1); limits 1 and 2 read as the full list (D2).

- **Table 1** agrees with the code. **Table 2:** 65 sites, 15 and 50, counted again.
- Digests, line numbers, `git apply --check`, the counts of new tests (46, 13, 26 and 2 marked) and the 40 red on main: confirmed.
- **Not checked:** the 32-line measurement behind "Why 5 digits", READY's own planted faults, and its memory figures.

Left, on this base with the package applied:
- `scripts/stage_release.py:710-722`: the repair still copies `root`, `pending_root` and `withdrawn` lines (D1; item 6).
- `agents/watcher_loop.py:2002, 2018`: stop reasons that can be shown damaged (D3).
- `agents/watcher_agent.py:3186, 3204, 3872`; `miner/dataset_authority.py:948` and its errors; `pool_contract.py:544-545` (D2, limits 1 and 2).
- `tests/test_b140_loop_staged_name.py:517, 534`: marks to take off with item 5's callers.

## 11. The withdrawn test

No line of the package holds "counted test", "commitment", "independent schedule", "governing commitment" or "counted".

## 12. Planted faults: old 9 of 9, new 22 of 26 caught

| # | New fault | Caught by |
|---|---|---|
| 10 | a name counts as released without its own digest | `test_one_released_version_does_not_open_the_block_of_another` |
| 11 | `manifest_sha256` not noted | `test_a_noted_digest_is_hidden_in_every_form` |
| 12, 13 | the block's predecessor, or its path, not checked | `test_one_released_version_does_not_open_the_block_of_another` |
| 14 | digits after a time stamp and a dash are skipped too | **not caught**: a name without its `daily3-` would then pass |
| 15 | cycle ids not stepped over | `test_ordinary_words_and_numbers_stay` |
| 16 | stray refusal reads another file | `test_stray_process_line` |
| 17 | the `load_rows` error is chained | `test_the_version_file_cannot_be_read_after_the_freeze` |
| 18 | only `OSError` and `ValueError` caught | **not caught** |
| 19 | the error's kind is dropped | `test_the_version_file_cannot_be_read_after_the_freeze` |
| 20 | a fixed word where the label belongs | `test_1_unreleased_shows_the_label` |
| 21 | names found in small letters only | `test_a_noted_digest_is_hidden_in_every_form` |
| 22 | `self.out` without the last check | `test_every_printed_line_passes_the_last_check` |
| 23 | an unknown state counts as released | `test_1_unreleased_shows_the_label` |
| 24 | a release frees only the version's own digest | `test_every_printed_line_passes_the_last_check` |
| 25 | the copied `bootstrap` line grants nothing | `test_a_repaired_bootstrap_line_answers_like_the_plain_one` |
| 26 | any text as `phase` on `bootstrap` | `test_damaged_record_is_unknown_for_every_digest` |
| 27, 28 | `completed` + `main`, or `intent` + `beside`, releases | `test_root_lines_by_placement_and_phase` |
| 29 | an `intent` line with a bad `placement` passes | **not caught**: it grants nothing, but table 1 calls it damaged |
| 30 | a pending root is given to the release role | `test_only_a_completed_root_beside_is_released` |
| 31 | look-alikes not looked for | `test_damaged_record_is_unknown_for_every_digest` |
| 32 | look-alikes of `sha256` and `schema` pass | **not caught** |
| 33 | only `RuntimeError` added for odd paths | `test_bad_arguments_are_unknown_and_open_nothing` |
| 34 | an unreadable pointer gives "not released" | `test_missing_or_damaged_pointer_is_unknown` |
| 35 | a pending root named by the pointer is refused | `test_root_lines_by_placement_and_phase` |

## 14. The smallest part that does the job

| Hunk | Needed | Why |
|---|---|---|
| `ReleaseStatus`, `release_status`, `_status_in_record` | yes | the answer a program asks for |
| Reader: the four kinds, `_ReleaseRecord`, step 7 of `check_released` | yes | reads go on after the first release line; rule 2b |
| Reader: `released` accepted on `bootstrap` | yes | main itself writes that line |
| Reader: any `phase` on `pending_root` or `withdrawn` is damage | no | chosen here; it causes limit 17 |
| Reader: look-alike check | no | it only guards against a misspelt line |
| `except Exception` for odd path objects | no | the loop passes text only; one line |
| `is_replay`, `version_released`, `shown_version`, `note_version`, `note_block` | yes | the label, and replay untouched |
| `shown_text`, 5 digits, capitals | yes | digests count as the name |
| `snapshot_changed_text` | yes; the label alone would be shorter | it keeps today's text after a release |
| Stray-process hunk; `note_block` in `pin` and `_freeze` | yes | a command line names the file; later errors hold digests |
| `DATASET_UNREADABLE` | yes | the error's text holds the path |
| Tests and module text | yes | |

## How it was run

- **Inputs:** `sha256sum -c --quiet SHA256SUMS_lead`: no error. **Trees:** two `git archive HEAD` trees (without `docs/exchange`) in `/var/tmp/l079a_scratch`. The package passed `git apply --check`, was applied to one, and gave READY's five digests.
- **Suites, one at a time, same result on both trees:** `test_dataset_histories.py` 60 pass; `test_stage_release_u3.py` 41; `test_walk_forward_gate_loop_hook.py` 17; `test_watcher_loop_lane_a.py` 30 (29, and G21 run alone with read-only git data); `test_stage_release_k3.py` 13 of 13 gates, its control KX0 fails on both. Highest peak: 519 MB.
- **Fixed paths:** no suite I ran names `/home/michael/distributed_prng_analysis`. The two `/home/michael` hits in lane A (1451, 1666) are comments. Pointer, ledger and seal names lie under a temporary folder:
  - `test_dataset_release.py:102-140`, whose sandbox `test_release_status.py` uses; `test_b140_loop_staged_name.py:68`;
  - `test_dataset_histories.py:479` (`tmp_path`); `test_stage_release_u3.py:29-46`;
  - `test_watcher_loop_lane_a.py:50`, `test_stage_release_k3.py:71`, `test_walk_forward_gate_loop_hook.py:30-31`: folders I set to scratch.
- **Not run:** the longer list of suites in ATTACK_l068a (blind gate, Step 3, `test_walk_forward_gate_apply.py` and others), for time. `agents/watcher_loop.py` is the same as in l072a, which did not run them either.
- **A slip:** my first repair probe hit its own time limit and was stopped. I split it, switched off disk syncing inside it, and left out four-line orders without `bootstrap`.
- **Cleaned up:** `/var/tmp/l079a_scratch` (both trees and all scratch) is removed; no process is left. The scripts in `probes/` need that folder made again.
