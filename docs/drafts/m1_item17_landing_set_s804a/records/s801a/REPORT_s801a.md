## Prior record

Searches, in this worktree at `ebb6f68`, with Q = `X-M1-ITEM17|M1-ITEM17|ITEM17|withheld_beside|withheld_digests|note_version|snapshot_changed_text|shown_text`:
- `grep -lE Q docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md`: no hit.
- `grep -rlE Q docs/exchange docs/drafts`: the four files of Beta's round R1 (names only; not opened).
- `grep -nE "B140|B201|B222|B226|C25|B97" docs/TODO_CONSOLIDATED.md`: rows at 445, 506, 521, 529, 562, 402.
- `grep -rnlE "cluster_notify|TFM_WATCHER_HALT_LEGACY|after cutover" docs`: names only; I did not read the hits for finding 1 below.
- Read: the package diff of s796a (loop and its test file), its READY and REPORT, the read s800a, and item 45's diff for the kill switch, the gate and the loop.

| Item | Label |
|---|---|
| `_halted`; F1 to F4; G1, N1, N2; E4 | ALREADY RECORDED: this step's order, READ_s800a.md, READY_i17_s796a.md |
| Findings 1 and 2 below | NEW, as far as those searches show |
| Changes a ruling | none |

Not searched: `logs/`, other machines, archives, the private repository, REV9.

# REPORT s801a: item 17 behind items 25, 7 and 45

**The package applies, no code line changed, and nothing is red.** `_halted` is covered and all four faults of the read are caught. Nothing here measures hit rate.

## Findings for the lead

1. **Item 45's alert can still send a staged name out, around the loop's last check.** With `TFM_WATCHER_HALT_LEGACY=off` and a stop file at the old path, the halt probe that `_halted` calls writes the whole reason to its log and hands it to `cluster_notify.sh`. I ran this with made-up files and did not start the alert program (`logs/alert_probe.txt`): the loop's own line shows the label, the other two show the name. The code is in `agents/safety/kill_switch.py`, outside this item. The loop runs replay only today, so it must be closed before real mode, not before this landing (READY, limit 24).
2. **A damaged block with the sum in capitals hides too much.** After it, the released version's name prints with the fixed word in place of its 12 digits until the process ends. No staged value comes out. The new F4 case shows it; I state it in limit 11 and changed no code.
3. **E4** waits for the owner. The mark `<LEAD: E4>` is in limit 11, with the read's rule as one sentence, "not built".

## How the patches apply

Every hunk applied; no refit was needed (`logs/apply.txt`).

| Patch | Offsets |
|---|---|
| item 25 | `chapter_13_orchestrator.py`: hunk 1 with fuzz 1; hunks 2 to 4 by 9 lines; hunk 5 by 19 |
| item 7 | `chapter_13_orchestrator.py`: hunks 2 and 3 by 34 |
| item 45 | `agents/watcher_agent.py`: hunks 6 to 16 by 30; `chapter_13_orchestrator.py`: hunk 1 by 8; `tests/test_why_report_flags.py`: hunk 1 by 32 |
| lw45 | none |
| item 17 (s796a) | `agents/watcher_loop.py`: hunks 6 to 10 by 7, the seven lines item 45 adds |

`package_i17_s801a.diff` has no offset on that tree. In all four files but `tests/test_b140_loop_staged_name.py` its added and removed lines equal s796a's (`logs/same_lines.txt`). Both ways of building the result give the same tree.

## What was added

- **`_halted`:** `("_halted", "self.out")` under `COVERED`, and `test_the_reason_of_the_stop_file`. It writes the reason as WATCHER does, with the name whole and with the 100-character cut leaving 9, 3 or 0 digits. It goes through the real halt probe, with every path made up. A staged name gives the label. A released whole name is shown; a cut one still gives the label (limit 22). Replay prints the reason as it is.
- **Other new places in `agents/watcher_loop.py`:** none. Items 25 and 7 do not touch the file; item 45 adds only this hunk. The gate also reads the stop reason now, but its refusals use only the source and the path.
- **F1 to F4:** one case each in two tests that were there.
- **The comment in the test file** now names this READY, so it should land at `docs/drafts/m1_item17_behind_s801a/READY_i17_s801a.md`.

The test file has 51 lines in and 5 out against s796a.

## Planted faults

`logs/planted.txt`: the read's four, 4 of 4 caught; four of mine at `_halted`, 4 of 4 caught. Green before and after. With s796a's test file on this tree, only the list of sites is red, as the order expected (`logs/old_test_file_on_new_tree.txt`).

## Suites

One file at a time, in the foreground, on the result. Highest peak 518 MB.

| Test file | Result |
|---|---|
| `test_b140_loop_staged_name.py` | 35 pass |
| `test_release_status.py` | 13 pass |
| `test_dataset_release.py` | 46 pass |
| `test_watcher_loop_lane_a.py` (with read-only git data) | 30 pass |
| `test_watcher_halt_persistence.py` | 59 pass |
| `test_walk_forward_gate_loop_hook.py` | 17 pass |
| `test_dataset_histories.py` | 60 pass |

Red only with the package: 0. Nothing was red, so no suite was run on the tree without item 17.

**Paths looked at first.** I searched the seven files for `/home/michael`, home-folder forms, `/tmp`, and pointer, ledger, seal and record names. The only `/home/michael` hits are two comments in lane A. The halt file names `/tmp/agent_halt` and three system folders, with its probe pointed at made-up files; no such flag and no alert program exist on this machine. All seven were run. The scratch tree holds no draw or pointer file.

## Runs that did not count

- My first F4 case did not catch F4, because the damaged sum itself kept the text short. I added a direct check of the held digest and ran the faults again; the log is that second run.
- Before that, two sub-cases were red on finding 2. The test now expects that text.
- One run of the item 17 test file took 54 seconds and the others about 3. I did not look for the cause; it was green each time.

## Not done

- The replay comparison, the grid and the other suites of s796a were not run again: no code line changed.
- `logs/` is git-ignored, so the logs here need `git add -f` to land.

No command was blocked. No memory stop. No commit, push, branch, stash, network or GPU use. The scratch folder `/var/tmp/s801a_scratch` is removed; the scripts in `checks/` need trees made again.
