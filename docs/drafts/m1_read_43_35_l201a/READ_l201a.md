# READ l201a: items 43 and 35, the last read of `delta_s866a.diff`

**Verdict: BREAK 0, GAP 1, NIT 4. It can land.** A corrected draw history stops an open search at the start of the next run. An ordinary new draw does not. One case is weaker than main: a pointer that cannot be read at the moment a run starts.

Base: `53f2404` (first command). Inputs: `sha256sum -c`, no fault. The six packages applied in the order given.
W = `agents/watcher_agent.py`, T = `tests/test_b175_step1_child_manifest.py`, both with the landing set.

## Prior record

**Searches:** `grep -rlE 'STEP1_SEARCH_VERSION_CORRECTED|corrected draw history'` over `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange`: no hit (`TB_RULING_*` includes the requests). `grep -n "B175 /" docs/TODO_CONSOLIDATED.md`: the row. `grep -n lineage docs/DATASET_PUBLICATION_SCHEMA_v1.md`: section 4. I read `REPORT_s866a.md`, `B175_WORDS.txt`, the first 60 lines of the READY and its lines about the pointer.

| Item | Label |
|---|---|
| A corrected history is a new lineage, opened by a person | ALREADY RECORDED (schema, section 4) |
| A search finishes on its own version | CHANGES A RULING (B175, 2026-12-19), by the owner's words of 2026-12-25, 6:09 PM |
| An unreadable pointer hides a correction from the run | ALREADY RECORDED as a limit (READY line 82, `REPORT_s866a.md`) |
| In that run Step 6 then reads the corrected draws, and main refuses such a run | NEW (GAP-1) |
| NIT-1 to NIT-4 | NEW |

**Not searched:** hosts, SER8, the private repository, `logs/` with the ruling files, project files outside the repository, the older reads in the set (l157a, l165a, l184a).

## What TFM can do now

- It stops an open search when the draw history was corrected, and names the two commands (W:1719-1724; T `test_only_a_corrected_history_stops_an_open_search`).
- It finishes an open search on its own version when an ordinary new draw comes out (W:1725-1729; same test, ordinary case).
- WATCHER's note for each step names the file that the step was given (W:3316; T `test_steps_3_and_5_take_the_searchs_histories`).

## 1. A corrected history stops, a new draw does not

Whole runs of Steps 1 to 6 on made-up files, with stand-ins for every child (`probe_results.txt`).

| Case | Result |
|---|---|
| One old draw changed; one draw taken away (new lineage) | stops, no child started; the same from Step 0 |
| Only adds a draw | runs Steps 1 to 6 |
| Correction, then an ordinary version | stops |
| Ordinary version, then a correction | stops |
| Correction comes out while Step 1, 2, 5 or 6 works | that run finishes, Step 6 on the version from its start; the next run stops |
| Ordinary version comes out at those places | that run and the next both finish |
| A window fails after the correction came out | the next search opens on the corrected history and runs |
| Step 1 again in the same run, after Step 2 | the correction is not seen until the next run |
| Pointer gone, garbage or a read error for a moment, no correction behind it | runs on its own version; does not look like a correction |
| The same, with a correction behind it | **that run goes on (GAP-1)**; the next run stops |
| The search's own version file gone or damaged | stops with `VERSION_MISSING` or `VERSION_DAMAGED`, also when there is a correction |

The look happens once in a run, when Step 0 or Step 1 is first prepared (W:1709-1724). There is no look before each child or at the end. Main has none there either: it also keeps one version for the whole run.

## 2. What the stop does

- **Text:** it gives the reason and the two commands. No draw value, no version name and no file digest. It shows the first characters of the search id (NIT-1).
- **State:** halt file written, no child started, the search stays open, every ledger row unchanged.
- **Next start:** it stops again, one text for each start, until he closes the search and opens the next. After close and open, the next start ran Steps 1 to 6 on the corrected history, in the same process and in a new one.
- **Credit:** a finished chunk's credit stays with the old search. That is right: the record names the version the chunk was run on. The new search starts at the beginning of its own range and does not use the old credit.

## 3. Main's protection

Main's behaviour was run with the switch off (`probe2_results.txt`).

| Case at the start of Step 1 | Main | Now |
|---|---|---|
| New draw | refuses | goes on (the owner's words) |
| Corrected history, new lineage | refuses | refuses |
| Own version missing or damaged | refuses, by lines | refuses |
| **Pointer cannot be read** | **refuses** | **goes on (GAP-1)** |
| Changed draws under the same lineage name | refuses | goes on (NIT-4) |

His stop flag is untouched: with his halt file in place nothing started, his text stayed, and no message went out.

## 4. Off and ordinary

I compared runs without a new version, with s866a's change to W taken out and put back: one Step 1 with the switch off, one with it on, and one whole run. Commands, handed-down record, ledger rows, texts and log actions were the same. The only difference is the new `dataset_files` entry in WATCHER's note, also with the switch off; that is intended. One Step 5 run id differs because it holds the time (`ordinary_diff.txt`).

## Findings

**GAP-1. A run that cannot read the pointer at its start can end on the corrected history.** W:1713-1718 and W:1691-1697.
- **Shown by:** `POINTER gone / garbage / eio, behind it changes_one_old_draw`. Step 1 ran on the old version, all six steps ran, and Step 6 read the corrected draws, with survivors and a model from the uncorrected ones. The READY names the missed look, but not Step 6 and not that main refuses here.
- **How likely:** very rare. A correction is made by a person, and the pointer must fail in the same moment. The next run stops. An unreadable pointer alone does no harm.
- **Smallest correction:** when the run's version is read later, at Step 2 (W:1691-1697, where `own` is None), compare its lineage with the search's and refuse with the same word. The search may still finish Step 1 on its own version.
- It need not hold the landing. The owner should know of it.

**NIT-1. The text cuts the search id and does not say how to get it whole.** W:1722-1724; the 300-character cut is in `_handle_escalate`. The close command needs the full id, and `--step1-search-status` prints it, but only the READY says so. The "Next" line names only clear-halt and start, which stops again. Seen at every correction. Correction: name `--step1-search-status` in the message in place of the two version names, which are cut off anyway.

**NIT-2. A pointer without the lineage field looks like a correction.** W:1719. The reader does not require the field (`miner/dataset_authority.py:88-95`), and nothing there is not equal to the recorded name. Shown by `ordinary_without_lineage_field`: it stops. It fails to the safe side. Not expected in an ordinary week: `scripts/verify_dataset_publication.py:55` lists the field. Correction: none needed, or say "lineage missing" instead of "corrected".

**NIT-3. No test covers a run whose version was already frozen when Step 1 is prepared.** Planted fault 4 stayed green. A whole run drops the freeze first (W:5286), so it takes a direct call of Step 1. Correction: one more case in `test_only_a_corrected_history_stops_an_open_search` that freezes the corrected version first.

**NIT-4. Changed draws under the same lineage name are not seen.** W:1719 compares names, not draws. Shown by `correction_in_the_SAME_lineage`: it runs. The release program refuses such a version (`scripts/stage_release.py:523-545`, by lines), so it takes a pointer written by hand against the schema. Correction: one sentence in the READY's limits.

## Planted faults: 3 of 4 caught

| Fault | Test file T |
|---|---|
| 1. Compares the version, not the lineage | caught, 14 red |
| 2. The freeze is not dropped at the stop | caught, 2 red |
| 3. The note names the run's version, not the file given | caught, 2 red |
| 4. No look when the run's version was already frozen | **not caught** (NIT-3) |

## What I ran

| File | Result | Peak memory |
|---|---|---|
| `tests/test_b175_step1_child_manifest.py` | 96 passed | 199 MB |
| `tests/test_watcher_b109_round_b.py` | 232 passed | 209 MB |
| `tests/test_why_report_flags.py` | 32 passed | 94 MB |
| My probes | 40, 13 and 3 passed; they print results, they do not judge | 176 MB (first) |

**Fixed paths.** A search for `/home/michael` in the three files, and in `test_watcher_b109_loopback.py`, gave no hit. The database, pointer and version files lie in the folder that pytest makes:
- T:31-49 writes them under `tmp_path`, and T:72 changes into it.
- `test_watcher_b109_round_b.py:788-802` writes them under `tmp`; the rig changes into it at `test_watcher_b109_loopback.py:66`.
- In `test_why_report_flags.py` the `daily3` and database names I found are quoted program lines. It reads git history and makes no repository.

**Not run:** any other test file, the suites of items 45 and 47, any real step, training or GPU job. Main's own code was not run on its own; its column above is this tree with the switch off, plus the lines.

## Said openly

- My first probe of close and open halted after Step 1. The cause was my made-up range, shorter than one chunk. I corrected the range and ran both probe files again; the results here are from the second run.
- For the planted faults and for point 4 I changed W in my own worktree and put it back; the bytes were compared both times.
- Never two test processes at once. Nothing was refused or killed.
- I made no other tree. My three remaining pytest folders in `/tmp/pytest-of-michael` are removed (31, 32, 33); pytest removed the earlier ones itself. The six packages are still applied in this worktree, not staged and not committed.
- Nothing here measures hit rate. TFM is judged only by whether its pools hit more often than k/1000 on draws the sieve never saw.

43 AND 35, THE LAST READ: BREAK 0, GAP 1, NIT 4; can land yes; a corrected history stops a running search yes (at the next run's start); an ordinary new draw stops it no; weaker than main anywhere yes (GAP-1, NIT-4); planted faults caught 3 of 4
