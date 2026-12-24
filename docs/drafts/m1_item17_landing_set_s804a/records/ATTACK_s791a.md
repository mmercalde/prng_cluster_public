## Prior record

Searches, in this worktree at `4128f4f`. Q = `X-M1-ITEM17|M1-ITEM17|ITEM17|withheld_beside|withheld_digests|note_version|snapshot_changed_text|shown_text`.
- `grep -lE Q docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md` (171 files): no hit. `grep -rlE Q docs/exchange`: no hit.
- `grep -nE "B140|B201|B222|B226" docs/TODO_CONSOLIDATED.md`: rows at 443, 504, 519, 527.
- Read whole: the delta, Beta's review, CHANGES, REPORT. READY from line 30 on, and its opening. ATTACK_l079a from line 60. The rest of it, and ATTACK_l068a, only by search.

| Item | Label |
|---|---|
| Q1, Q3, Q6, Q7 | ALREADY RECORDED: Beta X-M1-ITEM17 R1 |
| E1, E2, E4, E5, N1 to N4 below | NEW |
| E3 | partly ALREADY RECORDED: limit 19 of the READY; the rest NEW |
| Changes a ruling | none |

Not searched: `logs/`, other machines, archives, the private repository, REV9. Not opened: `READY_l072a.md`, the review request.

## Result

**BREAK 0, GAP 5, NIT 4. Ready to land: yes, if limits 11, 19 and 20 are corrected as below.** Every leak found needs a damaged or crafted record in a workspace that is not a replay, and the loop still refuses such a workspace. Nothing here measures hit rate.
Inputs: `sha256sum -c` clean. The package applies to main and gives the five sums of the READY. No memory stop, no blocked command.

## Findings

| # | Class | What happens | Smallest answer |
|---|---|---|---|
| E1 | GAP, Q1 not fully closed | A pointer sum that **is** being held back can still be printed. The loop remembers only the *sum* a digest stood beside, not the name. First block: name of A, sum of released C, pointer sum of staged B; it is held back. Second block: C's own, with the same pointer sum; it is cleared and printed whole. So limit 19 ("held back only once this process has seen it beside an unreleased version") does not mean it stays held. 108 of the 54,432 grid cases where the sum was held just before. It needs two damaged blocks in one process; a refusal ends the process, so I know no ordinary way to it. | State in limit 19, or remember name and sum together (`agents/watcher_loop.py:564-572`) |
| E2 | GAP, older than this round | One crafted context prints a staged **file name**. Version id = B's id + `-` + A's first 12 digits, with A's sum: `note_version` looks only at the part after the last dash (`:555`), so the whole text counts as a released name, and `shown_text` (`:606`) then passes B's name because the text starts with it. Shown through `CHILD_UNKNOWN` in a fresh process. l077a does the same. | State, or accept only a full version name |
| E3 | GAP, wording | Limit 19 names only the sum of a staged *pointer*. In a fresh process the staged **version's own sum** is printed as well, and both are printed from `manifest_sha256`, `lineage_id`, `record_count` or an unknown key. The version's sum also passes as a folder name in `path`. | Widen limit 19 |
| E4 | GAP, new in this round | Too much is hidden. After one block with a released version's name and pointer sum but a missing, odd or staged sum, that version's own pointer sum stays hidden for the whole process, also after the right block is noted again. The refusal then gives the short text where l077a gave the whole one. Limit 11 ("until it notes it again") is not true here. The short text still names both versions and the fields that differ. | State in limit 11 |
| E5 | GAP, tests | 7 of 10 planted faults are not caught (below). The code is right in all seven. | State, or add when touched |
| N1 | NIT | The `try/except` in the stray check also works outside replay. Beta's Q6 asked only for the replay guard. It gives the refusal back that main gives, so I would keep it. No other changed line falls outside Q1, Q3, Q6 and Q7. | none |
| N2 | NIT | A name in a damaged marker that lost its front (`20400103T...Z-657d69610bd8.json`), or is written with `_` or another dash, keeps its 12 digits. Limit 20 covers the digits, but its "a version name is a label" reads wider. | Word in limit 20 |
| N3 | NIT | Before a workspace exists, the loop's own folder is hidden if a part of its path is 64 hex digits (`cwd is /srv/VERSION_NAME_WITHHELD/ws`). `WORKSPACE_PATH_MISMATCH` then does not say where it ran. | Word in limit 20 |
| N4 | NIT, older | A half-built workspace object without `watch_pointer` raises `TypeError` in `note_block`. `load_workspace` refuses such a marker first, so no run reaches it. | none |

## Q6: replay equals main

211 calls of the real `main_entry` on each tree, with stand-ins for WATCHER's steps and Chapter 13: ordinary cycles in both history modes, eight ways Step 6 can end or die and the restart, 19 kinds of `context.json` (missing, empty, broken, 2,000 deep, unreadable, a folder, a dangling link, wrong types, changed and re-hashed) at three cut points with and without a stray process, approve and reject, broken version files and pointers, operator arguments, broken markers.
- Compared: printed text, exit code or raised error, 4,724 files with their content, and 9,145 opens, listings, renames and removals. Time stamps, process ids and digests were replaced by tokens.
- **199 are the same. The 12 that differ are the damaged markers holding a name or a whole sum**, which Q3 asks for. (Six of them also list "files": only the numbering of my digest tokens moved, because the sum is gone from the text.)
- The release module was never loaded. The opens of child processes were not traced.
- Not reached in this run: `SNAPSHOT_CHANGED` and `CHILD_STILL_RUNNING` in replay. The first is held by `test_5_replay_texts_...` and the round's own comparison; the second is covered only by lane A, which passes on both trees.

## Q1: the mixed record

- 317,520 cases: each of the five fields from A (current), C (released) or B (staged), after 976 orders of earlier blocks. Once B's own block had been noted, nothing of B was printed in any case; on l077a it was in 976.
- Printed in the package: 984 cases where B's pointer sum was never seen and 108 where it was seen only beside released versions (limit 19), and the 108 of E1. In this grid only the pointer sum ever came out, never B's name or own sum.
- The normal released pair prints main's text. 216 mixed blocks through the real `_freeze` and `main_entry` gave the same text as the direct call.
- 228 odd values (none, numbers, lists, bytes, 2 million characters) in six fields: no crash, no leak.

## Q3: before a workspace

Whole names, cut at the end, in capitals, inside a path, with a sum beside or glued on: the label and the fixed word. Whole sums in either case, also inside a longer run: the fixed word. Shorter or split sums pass (limit 20). Long texts take under a second.

## Q7

Five other failures were put in place of the known one. The freeze-log test was red on all five. The error test was red on the three that touch what it runs; the other two (an error in the freeze itself, a silent log) come after its failure and leave it rightly green.

## Planted faults, all in changed lines: 3 of 10 caught

| Not caught | What it would do |
|---|---|
| P2 a version's own sum is not remembered beside itself | a released block that claims it prints it |
| P3 the list beside a sum is changed only in a copy | a sum seen beside two versions is never shown again |
| P4 no workspace: only runs of exactly 64 digits | a sum with one digit in front is printed |
| P6 the block check looks at capitals | an upper-case sum stands in the refusal's detail; the last pass still hides it on the screen |
| P7 the block check looks at `manifest_sha256` only | a held sum in `lineage_id` stands in the detail; same |
| P8 only two error classes caught in the stray check | another error replaces the refusal |
| P10 a released name with digits glued on is shown | the glued digits are shown |

Caught: P1, P5, P9. Each uncaught fault was shown to change behaviour (`logs/fault_effects.txt`).

## The READY's sentences

- **True as worded, where I checked:** limits 4, 18's count of sites (65 = 18 + 47), 20 (but N2, N3), 21; the line numbers of table 2; "replay output is unchanged for a valid replay marker".
- **To correct:** limit 11 (E4), limit 19 (E1, E3), limit 20 (N2, N3). "What item 16 can rely on" 3 is too wide because of E2.
- **Left out:** E2, E5.
- Not checked again: everything marked "carried", and limits 1, 2, 6 to 10, 12, 13, 15 to 17.

## Suites

One file at a time, foreground. Highest peak 703 MB. I looked at the paths first: every hit stays in a temporary or scratch folder; the two `/home/michael` hits in lane A are comments; the blind file's default folder was set to scratch.

| Test file | Main | Package |
|---|---|---|
| `test_b140_loop_staged_name.py`; `test_release_status.py` | not on main | 31 pass; 13 pass |
| `test_dataset_release.py` | 40 pass | 46 pass |
| `test_dataset_histories.py` | 60 pass | same |
| `test_watcher_loop_lane_a.py`, `test_why_report_flags.py` (both with read-only git data) | 30 pass, 32 pass | same |
| `test_walk_forward_gate_loop_hook.py`; `..._apply.py` | 17 pass; 77 pass, 1 skipped | same |
| `test_walk_forward_gate_blind.py`, without `test_io_state_root_refused_main_tree` (it makes a git repository) | 225 pass | same |
| `test_b183_ledger_header.py`, without H10, H11, H16 (they load a forbidden file) | 15 pass | same |
| `test_b179_no_final_before_target.py`; `test_attack_s519a.py` | 13 pass; 7 pass | same |
| `attack2_item7/test_io_apply.py` | 16 pass, 1 red (`test_X3_2_...`) | same: main's own |

The new b140 file was not run on main; the round's log has that. My first start of the suites failed on a shell setting in my own runner before any test ran. The scratch folder `/var/tmp/s791a_scratch` is removed; the probes need trees made again.
