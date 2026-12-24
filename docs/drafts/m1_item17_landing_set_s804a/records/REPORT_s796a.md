## Prior record

**Searches run**, in this worktree at `e221909`, with Q = `X-M1-ITEM17|M1-ITEM17|ITEM17|withheld_beside|withheld_digests|note_version|snapshot_changed_text|shown_text`:
- `grep -lE Q docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md`: no hit.
- `grep -rlE Q docs/exchange docs/drafts`: the four files of Beta's round R1.
- `grep -nE "B140|B201|B222|B226" docs/TODO_CONSOLIDATED.md`: rows at 443, 504, 519, 527.
- Read whole: the attack, its probes, CHANGES and REPORT of s788a. READY of s788a from line 26 on, and its opening. Beta's review in its first part.

| Item | Label |
|---|---|
| E1 to E5, N1 to N4 | ALREADY RECORDED: ATTACK_s791a.md |
| E1 and E4 exclude each other | NEW |
| A cut released name now shows the label | NEW, follows from your point 2 |
| Changes a ruling | none |

**Not searched:** `logs/`, other machines, archives, the private repository, REV9. `claude/ADVISOR_TO_LEAD.md` is not among my inputs; I know it from your order only.

# REPORT s796a: item 17, the last corrections

## Result

E1 and E2 are closed, and all seven faults are caught. **E4 is not closed.** Main moved only by the four exchange documents. Nothing here measures hit rate.

| Point | Before (s788a) | Now |
|---|---|---|
| E1: held pointer sum printed, of 54,432 grid cases | 108 | 0 |
| E2: the crafted version id prints the staged file name | yes | no |
| E4: main's text again after the right block | no | no |
| E5: planted faults caught, of the attack's ten | 3 | 10, with P2, P3, P4, P6, P7, P8, P10 among them |

Changed in `agents/watcher_loop.py`: 19 lines in, 12 out, comments included. In the test file: 75 new or changed lines, three new tests (34 in all). `utils/dataset_release.py` and its two test files are byte for byte those of s788a.

## For the lead

1. **E4 against E1.** They cannot both hold: a right block after a damaged one of its own version, and a second damaged block that claims a staged pointer's sum, give the loop the same facts, so E1 wins. What remains:
   - After such a damaged block, `SNAPSHOT_CHANGED` gives the short text for that version until the process ends. It names both versions and the fields that differ.
   - Two more damaged blocks now have this effect: one with a wrong name and one with no name, beside the right version sum. In s788a these cleared.
   - A refusal ends the process, so I know no ordinary way to it.
2. **Point 2 changed two earlier expectations.** Two tests expected a *cut* released name to be shown. By your wording only a whole name is, so they now expect the label. The one place it shows: a stray process's line that was cut at 200 characters inside a released name.
3. **What may touch a name.** I allowed blanks, quotes and the marks of a path, an option or a list. Without them the ordinary messages after a release would lose the name (limit 22).

## The grid and the replay

- **Grid, 317,520 cases** (`logs/mixed_record_pkg.txt`): once the staged version's own block was noted, nothing of it was printed, in 105,624 of 105,624 cases. Still printed: 984 cases where its pointer sum was never seen, and 108 where it was seen only beside released versions (limit 19).
- **Replay** (`logs/replay_compare.txt`): 211 calls on main and on the result. 199 are the same; the 12 that differ are the same 12 damaged markers as in the attack.

## Tests with each fault

- `logs/red_first_new_tests_on_s788a.txt`: the new test file on the s788a loop is red in 24 places, all for E1 and E2. The E5 cases are green there, as they should be: that code was right.
- `logs/planted.txt`: the attack's ten faults and seven of my own in the new lines, 17 of 17 caught; green before and after. For P9 and P10 I brought the replaced text up to date, because that line changed (`checks/plant_s796a.py`).

The grid, the red-first run and the planted faults ran before one last re-wrap of a comment line in `shown_text`; the replay and all suites ran on the final files.

## Suites

One file at a time, in the foreground, on the result. Highest peak 703 MB.

| Test file | Result |
|---|---|
| `test_b140_loop_staged_name.py`; `test_release_status.py` | 34 pass; 13 pass |
| `test_dataset_release.py`; `test_dataset_histories.py` | 46 pass; 60 pass |
| `test_watcher_loop_lane_a.py`; `test_why_report_flags.py` (both with read-only git data) | 30 pass; 32 pass |
| `test_walk_forward_gate_loop_hook.py`; `..._apply.py` | 17 pass; 77 pass, 1 skipped |
| `test_walk_forward_gate_blind.py`, without `test_io_state_root_refused_main_tree` (it makes a git repository) | 225 pass |
| `test_b183_ledger_header.py`, without H10, H11, H16 (they load a forbidden file) | 15 pass |
| `test_b179_no_final_before_target.py`; `test_attack_s519a.py` | 13 pass; 7 pass |
| `attack2_item7/test_io_apply.py` | 16 pass, 1 red (`test_X3_2_...`); main has the same red |

Red only with the package: 0.

**Paths looked at first.** I searched these files for `/home/michael`, home-folder forms and the pointer and record file names. The only `/home/michael` hits are two comments in lane A. The blind file's default folder is under the home folder; I set it to scratch. Pointer, ledger and seal files are made up, in temporary folders.

## Runs that did not count

- **First suite start:** my runner stopped on a shell setting before any test ran.
- **Second start:** I had put the temporary folder in `/dev/shm`. The gate refuses state there by design, so four gate files were red, `test_io_apply.py` on main too. I ran them again on disk; the table shows those runs.
- **Replay on the package:** the first run hit my own limit of 110 seconds, on a busy machine. I ran it again whole.

## Clean-up

No command was blocked. No memory stop. No commit, push, branch, stash, network or GPU use. The scratch folders `/var/tmp/s796a_scratch` and `/dev/shm/s796a` and my two copies in `/var/tmp` are removed. The scripts in `checks/` need trees made again.
