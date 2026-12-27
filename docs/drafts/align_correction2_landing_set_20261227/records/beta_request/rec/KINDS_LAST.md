# The comparison on the final package, 2026-12-27

Package `a4d71c29ef95` with `console_limitation.diff` `bc16d58fb3e6` over `72128a7` (tree `6ff5918108a9`) against `72128a7` alone. The same scripts as on 2026-12-26 (sums in `logs/kindsG/scripts_sums.txt`). Kamrui, processor only, made-up draws, one kind after the other, a new empty folder. 8:59:09 to 9:01:24 AM, exit 0; the safety check refused nothing. All 1,438 outputs are kept in `logs/kindsG/` under `SHA256SUMS`, compared after the copy.

| Kind of folder | Files | Different |
|---|---|---|
| none, clone_none, old_practice, real, clone_old, clone_real | 74 each | 0 each |
| unreadable, list, clone_unreadable (a damaged marker) | 74 each | 48 each |
| lost: an aligned practice without its marker | exits read | main goes on; the package stops Step 3 (exit 1), Step 5 (2), Step 6 (1) |

"0 different": 27 files byte for byte, 47 equal but for clock, speed, memory and random ids. **The 144 lines of the damaged kinds and both lists of exit codes of the lost marker are the same as in the run on the frozen package;** their causes stand in `KINDS_FINAL.md`, with its correction.
What this does not show: the check of the target itself. It acts only on rows with a place, and none of these kinds has any. That is in the package's own tests.
