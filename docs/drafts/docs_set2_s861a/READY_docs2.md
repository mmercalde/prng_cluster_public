## Prior record

Searches: `REPORT_s861a.md` (same folder) and `REPORT_s865a.md` (not landed; its list is short: the to-do, the proposal's sections, Beta's review of item 21, `docs/CHAPTER_13_AUDIT.md` S6), run on `53f2404`.

| Item | Label |
|---|---|
| Item 62 (row A15, the netconsole row, LEADS L-3) | ALREADY RECORDED as open; done on the hosts, NEW to main |
| Item 61 set aside; Beta's messages; the first practice run and its conversations | NEW |
| The owner's cutover of the stop flag; the backup's waiting installed | NEW |
| Nine miner test files without two fields | ALREADY RECORDED in part (the red S172 suites row) |
| Four test files of item 59 run after the landing | NEW |
| Chapter 13's triggers in the first practice run | NEW to main |
| Wording of row B158 and five older records | NEW |
| The owner's texts of 2026-12-25, 4:05 to 6:20 PM (from the lead's copy; the ruling file on VM101 was not read) | NEW to main |
| Row B175, his ruling of 2026-12-19 | CHANGES A RULING, by the owner's own words of 2026-12-25, 6:09 PM |
| Full training curves as a switch | ALREADY RECORDED (B128 (c), his yes of 2026-12-09); taken up, NEW |
| The four gaps of a survivor's attribution | ALREADY RECORDED for the most part (`docs/CHAPTER_13_AUDIT.md` B15, S6; the P0-C row); the call in the loop: his yes of 6:20 PM, NEW |
| Item 21: no gap | NEW; Beta's position of 2026-12-23 (keep the row open) is named beside it |
| Chapter 14 proposal v2.0 | ALREADY RECORDED, parked; the note adds its four directions, no work |

Not searched: the hosts, the private repository, `logs/` (the owner's ruling files), files outside the repository.

## What lands

One commit on `53f2404`, **first and alone, nothing beneath**: 25 paths, and the late ones (`landing_paths.txt`). By the owner's hand: none. No program line, apart from the one `curl` line.

- **`repo_line.diff`**: that `curl` line in two installer scripts (item 62). **`runbooks_edit.diff`**: the netconsole runbook and the two sums in the Stage 4 session runbook.
- **`note_i59.diff`**: a new note beside item 59's record; its landed files stay as they are.
- **`wording_edit.py`**: six places in five older records. It goes by the sha256 of each file before and after.
- **`todo_edit_docs2.py`**, with `--item21`: section 0 gets the owner's texts of 2026-12-25, one line each. Rows A15, B8, B97, B111, B112, B118, B128, B129, B139, B158, B175, B224 (its hash), B234, attribution activation (P0-C), Chapter 14 diagnostic-guided learning, audit-only triggers (item 21), the netconsole row, the red S172 suites row; the new row A26; the top line.
- **`i62/`**: item 62's paper and report, the given bytes. **`add_late.py`**: the late files.

**Ready, not landed, behind this set:** items 26, the join (25 and 31), 27, 19, 4, 43 with 35, 8 part A, and M2's first play. **Being built, not landed:** the console part, the full curves, the attribution call, item 16's last round. `REPORT_s861a.md` was written when three of these were to land before this set; the order here replaces that.

## How to stage

1. `add_late.py` first. It fills the chat file's sum in `todo_edit_docs2.py` and makes `landing_paths.txt`, `landing_list.txt` and `SHA256SUMS` anew.
2. `git apply` for `repo_line.diff`, `runbooks_edit.diff`, `note_i59.diff`.
3. `python3 -I wording_edit.py <staging, full path>`
4. `python3 -I todo_edit_docs2.py <to-do> <new file> --prev 53f2404 --date <YYYY-MM-DD> --final --item21`, then put the new file in place.

Every anchor must be there once, or the script stops and writes nothing. Row A26 is new; no B number is taken.

## The late files

| File | Checked by `add_late.py` | Lands on |
|---|---|---|
| Beta's messages | size and sha256, given on the command line | `docs/exchange/from_beta/CHAT_BETA_MESSAGES_20261224.md` |
| the conversations | sha256 `52ceecdf…`, fixed in the script | `docs/drafts/practice_run_20261225/CONVERSATIONS_20261225.md` |
| the practice record, 380 files | the count and its own `SHA256SUMS`; the folder `replayed_do_not_count` is left out | `docs/drafts/practice_run_20261225/record/` |

- `.gitignore` holds `*.json` and `*.log`: stage the record with `git add -f`.
- The repository has a public mirror. The script prints `LOOK before landing: <file>:<line>` where a late file seems to name a power fault, an e-mail address or a key. It does not stop for these: a person reads those lines, and looks through the record for private details, before the landing.

## READY

Ready on `53f2404` after the late files and the proof in `PROOF_LIST_docs2.md`.
Base: `53f2404354a358b7b78569401072b2d4d0920838`. Proof and scratch folders: none left.

Nobody has attacked the to-do script or `add_late.py`. Nothing here measures hit rate.
