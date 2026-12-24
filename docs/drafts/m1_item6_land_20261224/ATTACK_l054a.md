# l054a: the one independent read of item 6 (M1) after the last cut (Codex cx-lh06)

## Prior record

**Searches run** (at `684a012`, this worktree):
- `grep -rlE '<term>' docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/` for `stage_release`, `RealStreamBinding`, `item 6` with `M1`, `REAL_LINEAGE_UNPROVEN`, `6-P2`, `STREAM_ISOLATION`, `hard.link|nlink`. I read the counts and first names; most hits were not opened.
- `grep` over the whole patched tree for every removed name.
- `~/l054a_inputs`: package, cut and READY read whole; `ATTACK_l038a.md` read whole; `ATTACK_l035a.md` not reread.

| Subject | Label |
|---|---|
| Earlier publication time refused | ALREADY RECORDED: READY, owner direction of 8:34 AM as READY quotes it |
| Hard links, one code for many causes, status not one snapshot, folder number reused, no binding on the command line, full name from `candidate_status` | ALREADY RECORDED: `ATTACK_l038a.md`, READY "Limits" |
| The new refusal has no test (GAP 1); seven more uncaught faults (GAP 2) | NEW |
| A practice run without a binding follows links and may sit inside a real root (GAP 3) | Same as main. l035a and l038a showed parts of it; READY does not state it |

Nothing is labelled CHANGES A RULING. `RealStreamBinding`, `REAL_LINEAGE_UNPROVEN` and `STREAM_ISOLATION` have no hit in the searched documents.

**Not searched:** REV9, the owner's ruling file, the host, ser8, the private repository, project files outside the repository.

## Result

**BREAK 0, GAP 9, NIT 7. Ready for the finisher: yes.** No finding means the package should stay off main. Nothing here measures hit rate.

- Only code was taken out, plus one new two-line refusal that READY names (`:811-812`).
- Status is unchanged: 541 of 541 `--real` calls give the same exit code and text before and after the cut.
- Practice is main's again: the 13 writer functions READY lists are main's text. The one practice function that differs is the pointer reader.
- Real `--stage` and `--release` were refused in every form and order tried, and the made-up real root never changed in those runs.

## How it was tested

- `sha256sum -c --quiet SHA256SUMS_lead`: passed. The package applies cleanly on `684a012`, and both files get READY's hashes. The package before the cut, plus the cut, gives the same two files.
- READY's base is `c7f34e3`. The script, K3 test, `pool_contract.py`, `dataset_authority.py`, `dataset_publication.py` and `staged_label.py` are identical on both bases.
- Two trees, on the Kamrui. Highest memory seen: 135 MB. Nothing was killed for memory.
- **Ports.** `common.py` passes `placement` only where the factory takes it, and records full texts. `p4_status.py`'s last two cases hook the reader status now uses. `d1_damage.py` and `k1_kill.py` stage their fixture without a binding.

**Things that went wrong in my own runs**
- My time limit cut off the first fault run, but it lived on for some seconds and planted faults under the next run. Two test processes of mine overlapped, against the brief's rule. The spoiled output is kept as `a6_faults_u3_SPOILED.txt`; I ran it again alone and use only that.
- One command that would have run several probes at once and deleted a work folder was blocked by the automatic check. I ran the probes one at a time, in new folders.

**Fixed paths.** No suite I ran contains `/home/michael`. Where they write:

| Suite | Where its files go |
|---|---|
| U3 | `tmp_path` (`tests/test_stage_release_u3.py:32`) |
| K3 | `K3_SELFTEST_DIR` (`tests/test_stage_release_k3.py:71`), set by me |
| B133 and the suites built on it | `B133_SELFTEST_DIR` (`tests/test_seal_damaged_b133.py:104`), set by me |
| `test_b179...` | `mkdtemp` (`:44`) |
| `test_practice_streams` | `<tree>/data` (`:58`), in my scratch tree |
| `test_walk_forward_gate_core` | `<tree>/data/wf_gate_u2_selftest` (`:7`), in my scratch tree |
| The others | `tmp_path`, or `TMPDIR` set by me; judged from a search for path words, not a full read |

**Suites**, one file at a time (`out/suites_lh.txt`, `out/suites_main.txt`):

| Suite | Package | Main |
|---|---|---|
| U3 | 41 passed | new file |
| K3 | 13 passed | 13 passed |
| 18 other files | no failures | not run |
| `test_walk_forward_gate_core`, `test_practice_streams`, `test_seal_damaged_b133` | 23, 2, 2 failed | the same tests fail |

I did not trace the 27 failures; my trees have no `.git`.

## 1. The findings of l038a on this package

| l038a | Now | Run |
|---|---|---|
| BREAK 1, killed bound `--stage` locks the stream | gone with its code | `k2_heal.py`: refused at once. `k1_kill.py` without a binding: 0 of 152 kills stuck |
| BREAK 2, earlier time refused | not changed, kept on purpose | `c2_cand.py` |
| BREAK 2, hard-linked backup refused | not changed, stated | `c2_cand.py` |
| GAP 1, known log and its locks opened by name | gone for bound runs; unbound is as main | `s1_swaps.py`, `s2_hard.py`, `w1_window.py` |
| GAP 2, messages without the file name | gone with its code | `d1_damage.py` |
| GAP 3, 37 faults not caught | most gone with their code. P09, P17, P18 and N04 stay; P21 is new, because its test went with the cut | `a7_ready_faults.py` |
| GAP 4, draw left out looks cancelled | not fixed, stated | `c2_cand.py` |
| GAP 5, one code for many causes | not fixed, stated | `p4_status.py` |
| GAP 6, no binding on the command line | not fixed, stated | `r1_cli_real.py` |
| GAP 7, not one snapshot; root swapped; number reused (20 of 20) | not fixed, stated | `p4_status.py`, `p3_binding.py` |
| GAP 8, harmless practice inputs refused when bound | gone: every bound practice call is refused | `g2_inputs.py` |
| GAP 9, full name from `candidate_status` | not fixed, stated | `p3_binding.py` |
| GAP 10, wrong READY sentences | corrected | read |
| NIT 1, 2 | gone with their code | read |
| NIT 3, 4, 5, 6, 7 | not changed | `p0`, `p6`, `p3`, `p4`, `c1` |

`b1`, `k2`, `s1` and `s2` stop with an error on this package. They expect a bound practice run to work, and it is now refused before any file is opened.

## 2. Was only code taken out?

`a1_code.py` compares every function and top-level statement with main and with the package before the cut. All lines that are in neither:

| Line | What it is | Harmless? |
|---|---|---|
| `:117-118` | the import list, shorter | yes |
| `:164` | `for_root` without `placement` | yes; no caller in the repository passes it |
| `:250`, `:255` | two lines of `read_pointer`, moved left when the bound branch went | yes |
| `:811-812` | a binding without `--real` is refused | yes, but untested (GAP 1) |

- `stream_paths` is main's text again, so taking the body in changes nothing.
- `read_pointer` is neither main's nor the earlier one. It is the earlier one without its bound branch.

**The reader against main** (`a4_reader.py`, 288 damaged or odd pointers): 235 give the same result or text. One, given by a path with `..`, keeps the `..` in the path it returns; no caller does that. The other 52 all have a wrong lineage **and** a second fault, and the package names the lineage first. In 8 of these main raises `TypeError`, which its command does not catch; the package refuses cleanly with exit 2. No pointer is accepted by one and refused by the other.

## 3. Status

- The status functions and the parser are the same text as before the cut. The binding class lost only `placement`.

| Probe | `--real` calls | Different |
|---|---|---|
| `c2_cand.py` | 68 | 0 |
| `r1_cli_real.py` | 396, plus 8 processes | 0 |
| `p4_status.py` | 60 | 0 |
| `g1_good.py` | 17 | 0 (one clock time in a name masked) |

- The only other change is in 42 bound practice writes: `STREAM_ISOLATION` became `REAL_BINDING_MISMATCH`, still exit 2.
- Status opens nothing for writing and works on a root without write permission (`a10_ro.py`).

## 4. Practice against main

| Probe | Cases | Result |
|---|---|---|
| `p0_parity.py` | 15 calls, 16 files | all files equal; 14 of 15 texts equal; exit codes equal |
| `c1_cli.py` | 58 command lines | 58 exit codes, file names and modes equal; 6 texts differ, only usage or help |
| `a8_cycles.py`: 4 draws, a damaged seal, a torn record line | 16 calls, 16 files, 9 release lines, 2 notices | all equal |
| `k1_kill.py`: killed before each disk call | 42 `--stage`, 34 `--release`, new and same process number | recovers by itself every time, on both |

The one `p0` difference is a pointer with a wrong lineage and a wrong digest: main names the digest, the package the lineage.

## 5. Leftovers

- `real=False` in `_check_version_file` and `_check_stream_files` (`:225`, `:231`) is never used; the only call passes `real=True` (`:313`). The `STREAM_ISOLATION` choice at `:228` can no longer be reached.
- The `--root` help still says "practice only in v1".
- No unused import or test helper. No text speaks of the removed guard.
- Nothing else in the repository asks for a removed name. The older READY and attack files do, as history.

## 6. Real writes

- `a5_orders.py`: 12,986 forms (all orders of the option groups with `--real`, a sample of orders without it, short and long spellings, repeats, odd spellings), each with and without a binding. All refused; the made-up root was compared after each call.
- `r1_cli_real.py` (264 forms, 8 processes) and `p2_writes.py`: the same.
- Three probes did write in a made-up real root, none through a real `--stage` or `--release`: a **practice** folder placed inside it (`p3`), a practice log that was a link to the real log (`w1`, calling `do_stage` directly), and the record helper called directly on it (`p2`). The code that writes is main's own text (GAP 3).

## 7. The faults READY calls uncaught

What would happen if the line were lost (`a9_uncaught.py`). The lines are present in the package.

| Fault | In use |
|---|---|
| P09, fields not checked | a pointer with text in `notes` or `4.0` as its count passes as sound; a bad time ends in a traceback |
| P17, real pointer not checked again at the read | a pointer swapped for a link after the scan would be followed; the scan still refuses one that was there before |
| P18, real version not checked again at the read | the same for the version file |
| P21, lock files not checked | a linked lock file goes unnoticed; status never opens it, so the answer stays right |
| N04, required file may be missing | no change seen; the read that follows fails with the same code |

## 8. Off is off

Yes. With no new option, exit codes and files are the same as on main in all 58 command lines. Usage and help text differ, and so does the message for a pointer with two faults (section 4).

## 9. Lines on the withdrawn test

None. The four terms do not occur in the package.

## 10. Planted faults

28 of my own (`a6_faults.py`), each run on U3. K3 was run only for F01, F04 and F05, the missed ones in practice code, and missed them too. K3 never uses `--real`.

| Fault | Caught by |
|---|---|
| **F01 binding without `--real` falls to practice (`:811`)** | **not caught** |
| F02 `main` drops the binding | `test_bound_real_status_hides_identity_and_writes_nothing` |
| F03 practice lineage check dropped | `test_practice_refuses_real_lineage_before_target_read` |
| F04 practice record count not checked (`:255`) | not caught |
| F05 pointer path not made absolute (`:248`) | not caught |
| F06 early command-line refusal gone | `test_disabled_cli_imports_only_stdlib` |
| F07 real writes not refused | `test_bound_real_status_hides_identity_and_writes_nothing` |
| F08 only `--stage` refused | `test_binding_admission[release]` |
| F09 root mismatch ignored | `test_binding_admission[root]` |
| F10 folder number ignored | `test_binding_admission[inode]` |
| F11 real lineage not compared | `test_bound_candidate_validation[lineage]` |
| **F12 real record count not checked (`:289`)** | **not caught**; a wrong count would pass as sound |
| F13 candidate never read | `test_real_status_pending_and_bad_manifest` |
| F14 candidate not tied to current | `test_bound_candidate_validation[other_predecessor]` |
| F15 other errors escape (`:807`) | not caught; traceback instead of a code |
| F16 `--real` without a binding falls to practice | `test_explicit_real_defaults_to_refusal` |
| F17 time rule dropped | `test_bound_candidate_validation[early]` |
| F18 hard links allowed (`:221`) | not caught |
| F19 linked path allowed (`:213`) | not caught; no probe case changed either |
| F20 other version files not scanned (`:238`) | not caught |
| F21 predecessor check dropped | `test_bound_candidate_validation[no_predecessor]` |
| F22 record rules dropped | `test_bound_candidate_validation[records]` |
| F23 empty digests accepted | `test_constructor_checks_binding` |
| P09, P17, P18, P21, N04 | not caught, as READY says |

READY's own table was planted again too: all 31 rows are right, by the test named or uncaught as stated.

## 11. READY's sentences

True as worded, except:

| Sentence | Finding |
|---|---|
| "Surviving uncaught faults are P09, P17, P18, P21 and N04" | True for the old list only. F01, F04, F05, F12, F15, F18, F19 and F20 are uncaught too |
| "6-P2 work is recorded at `docs/TODO_CONSOLIDATED.md:528`" | True on READY's base; that row has moved on `684a012` |
| `p0`, `p4`, `g1` "NOT CHECKED" | Now run: sections 3 and 4 |
| Base `c7f34e3` | One commit behind; the files involved are the same |

READY's own memory limits, first launch and scratch logs cannot be checked from here.

**What is left**
- New refusal untested: `:811`.
- Real record count check untested: `:289`.
- Linked files refused, a backup by hard links included: `:221`.
- Earlier time refused: `:322`.
- Two reads, not one snapshot: `:314`, `:318`.
- Root swapped after its check: `:311`.
- No binding from the command line: `:98-105`.
- Real writes refused, by design: `:305`.
- Practice follows links, as on main: `:502`, `:725`.

## 12. The smallest part that does the job

Requirement: a caller can tell whether a real published version is sound, without writing anything.

| Hunk | Needed | Why |
|---|---|---|
| Docstring | yes | says that status exists and writes do not |
| `RealStreamBinding`, `verify_root` | yes | the trusted root, lineage and digests |
| `_isolated_file`, `_check_version_file`, `_check_stream_files` | yes | refuse linked files |
| Their `real=False` default | no | never used; harmless |
| `_unique_pointer_fields`, `_read_real_pointer`, `_real_status` | yes | this is the status |
| `_published_before` | yes | the time rule the owner kept |
| `--real`, `_run`, refusal of real writes | yes | the way in, and its limits |
| Refusal of a binding without `--real` | yes | otherwise the binding would be silently ignored |
| `--re` alias | yes | `--re` meant `--release` on main |
| Parser moved up, refusal before imports | no | the later refusal also works; harmless |
| Lineage check first in `read_pointer` | not for status | keeps practice from opening a real version file |
| U3 tests | yes | they cover the status |

## For the advisor: every finding

| Finding | Class | Limit or own row | Sentence for the record |
|---|---|---|---|
| 1. New refusal untested (`:811`) | GAP | stated limit | "The refusal of a binding without `--real` works in every run made, but no test in the suite holds it." |
| 2. More uncaught faults than READY lists | GAP | stated limit | "The suite also does not hold the real record count check, the hard-link and link refusals, the scan of other version files, the catch-all for odd errors, and two details of the practice reader." |
| 3. Practice without a binding follows links, and may sit inside a real root | GAP | stated limit | "Practice runs have no protection against links into a real root, exactly as on main today." |
| 4. Hard-linked files refused | GAP | stated limit | "A backup made by hard links, or a leftover second link to a version file, makes status refuse a sound version." |
| 5. One code, many causes, no file name | GAP | stated limit | "A refusal says that something is wrong, not what or where." |
| 6. Draw left out by mistake | GAP | stated limit | "Status cannot tell a draw left out by mistake from a cancelled draw." |
| 7. Not one snapshot; root swap; folder number reused | GAP | stated limit | "The answer describes the moment of reading, and a remade or swapped folder is not always noticed." |
| 8. No binding on the command line | GAP | own row: the first caller | "Status can only be asked from Python, and no program asks yet." |
| 9. `candidate_status` gives the full name | GAP | stated limit | "The older `candidate_status` function still returns the full name of an unreleased candidate." |
| 10. Unused `real=False` default | NIT | none | "Harmless leftover." |
| 11. `--root` help says practice only | NIT | none | "The help text is one version behind." |
| 12. Order of messages when a practice pointer has two faults | NIT | none | "The package names the lineage first; main names the other fault." |
| 13. Wrong type given as binding or field | NIT | stated limit | "A caller's mistake with the binding ends in a Python error, not a refusal code." |
| 14. Same content with other spacing | NIT | none | "A candidate equal to current except for spacing is refused as unproven." |
| 15. `--real` ignores `--delay-config` and `--primary-arm` | NIT | none | "Options that belong to a release are ignored by status." |
| 16. READY's base and one line number are a commit old | NIT | finisher | "Pin READY to the landing base." |

**None of these means that the package should not land.**

## Scratch

Both trees and all scratch were under `/tmp/l054a.m74T`, now removed. Left in the worktree: this folder only. No commit, push, branch or stash; no network; no real data read.
