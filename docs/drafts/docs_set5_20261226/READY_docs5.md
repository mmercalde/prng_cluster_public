# Documents set 5 (l236a, corrected by l237a, read by l238a, laid on correction 2 by the launcher, 2026-12-27): the master to-do list and the parallel plan brought up to date; documents only

Base: 9691f25ce190afaf4a60a8361cef4758ec5ded0d (l236a, l237a and l238a worked on 72128a7)
Proof and scratch folders: none in the repository; l238a's scratch `/tmp/l238a_scratch/` on the Kamrui (removed at the end of l238a); l237a's `/tmp/l237a_scratch/` and l236a's `/tmp/l236a_scratch/` were removed by them; the worktree `~/.local/state/api-agents/worktrees/20261227-092701-l238a` is the launcher's.

| What | Where | From |
|---|---|---|
| Section 0 opens with four points, A production, B selfplay, C machine learning, D console, each Works / On main but off / Next / Held; then a line on correction 2 (landed `9691f25`, off by default) and its first use, the third practice run, a line on v1.4a's board as a snapshot of 2026-12-23, and a line of three holds in no row; the line under the priorities of 11:12 AM on correction 2 | `docs/TODO_CONSOLIDATED.md` section 0 | the rows, main at `72128a7`, the M1 table in short, for correction 2 row B241 and Team Beta's text of 2026-12-27; proofs in `PAGE_l236a.md` |
| Section 1 counted anew on the edited list, opening with: open 323 in all (204 with a column, 119 without); 45 not decided by their words; PARKED 8; closed 152 (DONE 145, of them 1 RECORDED; SUPERSEDED 7); 528 rows. The count of 2026-12-07 stays below as history | the same, section 1 | `count_rows_l236a.py` (reads only; prints the same sentence) |
| Section 2 made anew: M1, M2, the rest (47, "nobody, by its words" said once), what waits on a named row (3), "wanted? not decided by its words" (7), Held; the list of 2026-12-01 stays below as history | the same, section 2 | every row read once, whole |
| Dated notes: B136 (its package is on main; stays open), B130 (SUPERSEDED), section 3 TensorBoard row (SUPERSEDED), section 3 launcher notes of 2026-12-07 (RECORDED) | the same, those rows | proofs in `CHANGES_l237a.md` |
| The read by somebody who wrote none of the set: BREAK 1, GAP 4, NIT 4; twelve statements corrected in `todo_text_docs5.md` (one line each at the end of `PAGE_l236a.md`); `delta_l238a.diff` is the set as l238a got it against the set as l238a left it | `READ_l238a.md`, `delta_l238a.diff` | l238a |
| The page and the changes | `PAGE_l236a.md`, `CHANGES_l237a.md` | l236a, l237a, l238a |
| Laid on `9691f25`, correction 2's landing: the lines on correction 2 say landed and off; the hash filled in for rows B235, B240 and B241; the count made anew. In the count script one word rule more, so that a row whose status begins with LANDED and says off counts as open, as section 1 says; it moves row B241 alone | `delta_refit_9691f25.diff`, the end of `PAGE_l236a.md` | the launcher, by hand |
| Owed words, 2026-12-27, afternoon: the third practice run stands as under way, no longer as held; row B240 stands under Held as deferred, no longer under what can start | sections 0 and 2 of the texts; the end of `PAGE_l236a.md` | the launcher, by hand |
| Parallel training: four rows noted as ACTIVE PRIORITY (owner 2026-12-27, 2:05 PM), a line in sections 0 and 2, the count made anew; the scope page | those rows; `PARALLEL_TRAINING_SCOPE_20261227.md` | the advisor's page; the notes by the launcher, by hand |

- Made by `todo_edit_docs5.py` from `todo_text_docs5.md`: `python3 -I docs/drafts/docs_set5_20261226/todo_edit_docs5.py docs/TODO_CONSOLIDATED.md OUT --prev 9691f25 --date 2026-12-27` (`--check` instead of OUT says whether it applies). On `9691f25` it gives sha256 `1d7a279ad13db6aec21f12e6343d4054c22b78042a0fa1af199d59ffddba365d` (on `72128a7` l238a's texts gave `339033aca01ec65df5c0a97d419382f49f5963e401a5f4ba856029012cb48f52`). Applied once; a second time it refuses ("this edit is already in the list"), and `--check` refuses the same way. Each place, and each of the eight rows, is found by its words and must be there once and as it was; every hex word in the texts is checked as a commit here. If another landing goes first, `--prev` is that landing's hash, and the edit refuses if a place it needs has changed. The script itself is not changed by l238a; behind it the launcher changed two phrases of its top line and lets it fill the landing hash into the three rows.
- No file outside the list changes, so there is no `package_docs5.diff`.
- Run again on the edited list on `9691f25` by the launcher, the last time after the owed words (Kamrui, 2026-12-27): `tests/test_todo_landing_check.py` 23 passed; `python3 -I scripts/todo_landing_check.py --base 9691f25`: pass.
- Tests on the edited tree (l238a, on `72128a7`), one at a time, in the foreground, two threads: `tests/test_todo_landing_check.py` 23 passed (peak 39 MB). `python3 -I scripts/todo_landing_check.py --base 72128a7`: pass ("todo landing check: pass against base 72128a7").
- No row added; no old text removed, but for the words "this commit" that became `9691f25` in the line above and in three rows (on `72128a7`: of the 1,255 old lines 1,249 stand word for word, the other 6 hold their old text whole). Something switched off is called off; made-up draws are called that; nothing here measures hit rate.
- `delta_l238a.diff` covers every file of the set but itself and the two hash lists (`SHA256SUMS`, `landing_list.txt`), which change with it.

## The finisher's part, joined behind the launcher's (2026-12-27, evening)

What stands above is the launcher's part alone. With this part three of its sentences change: there is a `package_docs5.diff` now, one file outside the list changes, and the list's sum is the one in the finisher's `PROOF_RECORD.md`.

- `docs/exchange/from_beta/CHAT_BETA_MESSAGES_20261224.md`: Team Beta's texts 58 to 69, made by `make69.py` out of the owner's ruling file, and one dated line on the numbers: there is no text 64, and the text of 2026-12-27, 9:32 AM is number 65.
- Row B196: two notes, `todo_edit_b196_notes.py`. No row added, no status changed.
- The landing runs `todo_edit_set5.py`: the launcher's edit, the two notes, one sentence in the top line.

## The rule of 2026-12-28 (finisher)

- `AGENTS.md`, section 4, point 9, and `CLAUDE.md`, section 1, rule 11: the owner's words of 2026-12-28, 7:56 PM, word for word. Nothing else in the two files changes.
- So `package_docs5.diff` now changes three files outside the to-do list, not one.
- Lines behind the two places move down: older notes that name a line there are off by that much.
