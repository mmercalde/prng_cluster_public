# Documents set 2: proof record (finisher, 2026-12-25)

Base `53f2404354a358b7b78569401072b2d4d0920838`, nothing beneath. Staged by the lead's `STAGING.md` (s865a) in a scratch clone on VM101; landed by the owner's hand, because `scripts/owner_land.py` adds files without force and 350 files of the practice record are `*.json` or `*.log`, which `.gitignore` names. The hand script adds exactly the files of `landing_list.txt`.

**The set.** Its sums are right, the three small diffs and the wording edit applied without a shift, every listed sum fits, no file outside the list changed, no conflict marker, no link, no file over 1 MB. `scripts/todo_landing_check.py` passes against the base. `bash -n` passes for the two installer scripts.

**Tests on VM101, 7:15 PM, on the staged tree without this page:** `tests/test_todo_landing_check.py` 23 passed, `tests/test_proof_select.py` 287 passed, `tests/test_proof_select_measured.py` 34 passed, `tests/test_stage4_miner_launch.py` complete, all gates green (it reads the corrected Stage 4 runbook).

**Not run, and why.** The core list was not run again: this set changes no program that any of its 13 files loads. It ran in item 20 part b's proof on SER8 (2026-12-25, `~/tfm_proofs/i20b-20261225`, with item 27 beneath); its one red there, `tests/test_registry_ll_register.py`, is red on main with the same text. The five test files that name a changed path only in a docstring were not run. The 300-draw practice run was going on VM101, so nothing that starts WATCHER, a coordinator or the card was started.

**Beta's messages** (`docs/exchange/from_beta/CHAT_BETA_MESSAGES_20261224.md`, 70,998 bytes): 29 messages, brought to VM101 by the finisher from the project's page. The terminal drops the arrow, the dashes and the raised two; a script put all 94 of them back and stopped at any other count than expected. Numbers 18, 24 and 29 are the advisor's own short texts and say so.

**Read for the public mirror by the finisher, by search over all added lines:** no password, key, token, chat number, e-mail address or name of a person's family; no sentence that names a cause of the restart. The practice record holds local addresses (`192.168.3.x`) and paths under `/home/michael`, as many files on main do. The new to-do text was read whole.

**Who read the scripts:** the to-do script and `add_late.py` have been read by nobody but their builder and, `add_late.py` and `wording_edit.py` only, the finisher. No attack was made. Nothing here measures hit rate.
