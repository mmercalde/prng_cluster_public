# REPORT s877a: three sentences in the attribution landing set

## Prior record

- **Searches** (this worktree, `c6ed5ce`): `grep -rlE 'ch14_attribution_landing_set|s877a|s875a'` and `grep -rlE 'practice_attribution|attribution (view|report|record)|loop_attribution'` over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (the requests too), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange`. The first: no hit. The second: the to-do and `docs/exchange/from_beta/CHAT_BETA_MESSAGES_20261224.md`, by file name; in the to-do I read rows B8 and B111 (its beginning) only. Read in the inputs: s875a's set, the console's READY, to-do edit and package (the attribution parts).
- **Labels.** The three untrue sentences: ALREADY RECORDED (s875a's report, "For the lead", point 2). What the console shows: ALREADY RECORDED (the console's READY). The new sentences and the option `--console`: NEW. CHANGES A RULING: none.
- **Not searched:** `logs/` with the ruling files, the hosts, VM101, SER8, the private repository.

## Result

HEAD `c6ed5ce`; `sha256sum -c --quiet SHA256SUMS_lead`: no complaint, exit 0.

1. **To-do edit.** The console's view is no longer called open. It says what `/training` shows of a record, and since which landing (option `--console`, mark `@HASH_CONSOLE@`).
2. **READY.** Condition 5 is "met", with that mark. The paragraph on the console says what it shows, that the import is by hand, and when it says "not recorded". Base line, folder names, file count and landing step 2 follow from it.
3. **A stop that was not there before.** s875a's edit ran without the console's row. Now it stops, and writes nothing, when row B111 does not name the console's set, when `--console` differs from the hash in that row, or with `--final` when `--console` is missing.

| Case | To-do edit |
|---|---|
| Console, 26, the join, 27 landed | written, no open marks; `scripts/todo_landing_check.py` passes |
| 26, the join, 27 landed, console not | stops: "row B111 does not name the console's set l216a" |
| Whole row, console first (then 26, the join, 27, 19, 4, 43 + 35, 8, M2, 24) | written, no open marks; the check passes |

The console landing directly before this one was tried too: written, the check passes. Older hashes of main stood in for landings that do not exist yet; the join's Beta answer was made up.

**Package:** `package_attribution_land.diff` is s875a's, byte for byte, as are `cut18.diff`, the proof list, `REPORT_s870a.md` and `records/`. It applied without a shift in every tree, and the six program and test sums agreed; behind the whole row `watcher_policies.json` has the other sum that `landing_list.txt` names. **Paths: 20,** the same but for the folder's name and this report in the place of s875a's.

## Carried over from s875a's report

- **Owed on SER8:** the whole of `tests/test_ll8_attribution_cycle.py`. It trains models.
- Its searches: also `grep -rlE 'nothing_imports_attribution_cycle|attribution_cycle'` over the same documents: LEADS, the to-do and 15 exchange files, by name only. The gate, l219a's correction and the package: ALREADY RECORDED.
- The gate alone: green, and red with each of three planted imports and two more. An untracked file that imports `loop_attribution` is not seen; a tracked one is.
- Item 16's fit has not been tried.

## For the lead

- `@HASH_CONSOLE@` stands three times in the READY. Fill it there too, then make its sum anew in `landing_list.txt` and `SHA256SUMS`.
- The console's set must land under `docs/drafts/console_practice_view_l216a/`, as its READY says; the stop looks for that path.
- `REPORT_s870a.md` still says that the console does not read these records. It is a dated record and stays as it was.
- "What the page shows" is read from the console's program and its READY. I did not open the page or run its tests, and no other test file was run: only text changed.

No command was refused. `/tmp/s877a_scratch` is removed. Nothing here measures hit rate.

ATTRIBUTION SET, TEXTS: three sentences true behind the console's landing yes; package the same bytes yes; to-do edit 3 of 3 cases; paths 20; set complete yes; open marks: `--console` (`@HASH_CONSOLE@`, also in the READY), `--prev`, `--date`.
