# Changes in s743a, against the s729a package

## 1. Code: `chapter_13_diagnostics.py` only (26 lines added, 12 removed)

| Place | Before | Now |
|---|---|---|
| `_lstat_previous()`, line 497, new | | One explicit lookup. "Not there" gives None. Any other error stops the run with the existing "left as it is, to repair" message |
| `load_previous_diagnostics`, 512 (under the lock) | `os.path.exists`: any error meant "absent", so the count started over | the explicit lookup |
| the same, reading after the file was found | "not found" passed through as a bare error, exit 1 | stops with the same message, exit 99 |
| `_check_previous_paths`, 538 (before the lock and before grading, and again before saving) | `os.path.lexists` hid an error, and the run went on | the explicit lookup; one result serves both the file-type check and the "output is the same file" check |
| `_replace_previous_diagnostics`, 587 | `os.path.lexists`: an error lost the permission bits | the explicit lookup |

`chapter_13_orchestrator.py` is unchanged; it gets the fix through these functions. The read inside `generate_diagnostics` stays where it was, so on the sealed route the grade is still written before the file is read, as for bad content.

**Seen by an operator:** a first lookup that fails before the lock makes the daemon keep the draw and try again at the next poll.

## 2. A dangling link and a folder in the file's place

Measured, `outputs/before_after.txt`.

| Case | Main | s729a | Now |
|---|---|---|---|
| Dangling link, saving run | carries on as a first run and creates the link's target | stops, exit 2 | the same |
| Dangling link, dry run | first-run result, exit 0 | the same as main | **stops, exit 99** |
| Folder, saving run | stops, exit 99, no repair text | stops, exit 2, file named | the same |
| Folder, dry run | stops, exit 99, no repair text | stops, exit 99, file named | the same |

`--once` always exits 0; where the table says "stops" it reports `outcome: error`.

## 3. The same pattern elsewhere

**On the previous file,** all in `chapter_13_diagnostics.py`; the orchestrator never looks it up itself:

| Place | State |
|---|---|
| the four lookups in part 1 | fixed |
| `load_json_safe`, line 100, shared by all inputs | not changed. For this file a hidden error there now stops the run, but the message says "not found" in place of the real error |
| `os.path.realpath` in `_check_previous_paths` | not changed. It ignores errors and falls back to the plain name; the direct check beside it still works |
| `os.path.exists(out)` at 545, the lookup of the **output** | not changed. If the output is another name of the previous file **and** its lookup fails, the refusal is missed. Needs both |

**On other files, not changed, for the lead to place (by reading, not tested):**
- `load_json_safe` also gives the default for the other inputs when their lookup fails. An unreadable prediction pool could then count as a miss.
- `chapter_13_orchestrator.py:269`, `:274`, `:1429` look for the halt files with `exists()`: an error reads as "no halt".
- `:325` and `:345` do the same for the new-draw flag.

## 4. Limits: old and new texts

Old = the review request as Beta read it. Full table: the READY.

| # | Old | New | Why |
|---|---|---|---|
| L1 | Bad content costs the daemon its draw | also one storage error inside the cycle, with a healthy file | result of this fix |
| L3 | "A wrong value inside the top-features list can still stop the run with a general error" | Top features is an object; hit-survivors members can do it too; the number checks accept true and false | Beta Q9 |
| L11 | "Of two draws that arrive while the lock cannot be had, only the last is processed... It needs a hung run or an unusable lock file that lasts from one draw to the next" | One refused poll is enough: A is lost if B becomes the latest before the next successful read | Beta Q3 |
| L13 | "...a rerun counts it again. Only the folder sync message says so" | The same warning applies after an archive failure; the program prints it only for the folder sync | Beta Q6 |
| L14 | "'Refused, try again' and 'damaged, repair it' both exit 2" | That is the standalone program. A lock open error, lookup or read error exits 99; an ordinary failed `--once` exits 0 | Beta Q10 |
| L16 | "By reading, both clear on commit" | Clearing on a clean landing is an inference; nobody has run it | Beta Q10 |
| L18(b) | failed sync, rename or folder sync | also a failed lookup after the grade is written | result of this fix; by reading |
| L18(c) | "a rerun gets full credit only if it comes before the next draw. If the next draw arrives first, one run grades both draws but credits only the last" | The dataset version the retry grades decides, not the arrival of a draw | Beta Q11 |
| L19 | none | `run_soak_c.sh:306-313` deletes lock files older than 60 minutes, held or not | Beta Q7 |
| L20 | none | A lock name hard-linked to another file is written into | Beta Q7 |

`run_soak_c.sh` is not changed.

## 5. Tests: 17 new cases in `tests/test_chapter13_previous_result.py`

| Test | Cases |
|---|---|
| `test_failed_lookup_is_not_an_absent_file`: Beta's case; `EIO` and `EACCES`; both programs; the first lookup, and the one after a found file; same bytes; retry gives 5 | 8 |
| `test_no_single_failed_lookup_loses_the_count`: every lookup of a run fails in turn | 2 |
| `test_absent_file_still_starts_over`: control | 2 |
| `test_daemon_keeps_the_draw_when_the_first_lookup_fails` | 1 |
| `test_a_name_that_is_taken_is_not_absent`: dangling link, folder; saving and dry run | 4 |

No existing test was weakened. `start_daemon` got an optional argument.
