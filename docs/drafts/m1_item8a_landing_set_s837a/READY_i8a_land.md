# M1 item 8 part A: the state backup waits while a draw is unreleased. Landing set (s837a, 2026-12-25)

## Prior record

**Searches run** (worktree at `e08f9ba`): `grep -rlE 'tfm_state_backup|state backup'` over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (requests too), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange`: the to-do and nine files of older threads (names only). `grep -rlE 'ITEM8A|item 8 part A|item8a|state_backup_defer' docs scripts tests *.py`: only the to-do. Rows B139 (`docs/TODO_CONSOLIDATED.md:472`, whole), B151 (`:484`) and C18 (`:589`) (their beginnings).

| Item | Label |
|---|---|
| Unreleased draws stay on VM101 | ALREADY RECORDED (B139) |
| The whole backup waits instead of skipping files | CHANGES A RULING (B139, 2026-12-11), by the owner himself, 2026-12-24 6:51 PM, in B139 |
| Gemini's Q2 and Q4; gap G1; the attack's limits | ALREADY RECORDED (`X-M1-ITEM8A` R1, `READ_i8a_s830a.md`, `ATTACK_l153a.md`); G1 is new to the to-do |
| This landing set | NEW |

**Not searched:** VM101 and its installed script, the ruling files in `logs/`, the private repository, SER8, the Kamrui.

Base: `53f2404354a358b7b78569401072b2d4d0920838` (main) with items 26, the join, 27, 19, 4 and 43 + 35 beneath; the finisher writes main's sha at the landing. Proof and scratch folders: none (two temporary trees, `/tmp/s837a.*`, removed).

## What TFM can do now that it could not before

The backup that leaves VM101 every two hours now waits by itself while a draw is unreleased, so stages of real draws no longer carry an unreleased draw away with it. It has been **on since 2026-12-25, 8:44 AM**, installed by the owner's hand. [2026-12-26 (finisher): since 5:44 AM of this day the installed program holds a repair of its second copy besides; its sha256 begins `774340440e20`, before that `2e4d00ed44a5`. A file list over 95 MB goes to GitHub in parts, and the error text of git goes into the log. The waiting for an unreleased draw is unchanged; the diff in this set is the one of 2026-12-25.] This commit switches nothing on; it records what runs.

- It takes the stage's own lock and asks the project's own status reader. If a draw is staged and not released, if a stage broke off, or if it cannot tell, it ends as `deferred` and leaves both copies alone. After the release it goes on by itself.
- **No draw waits today**: real stages are still switched off (`scripts/stage_release.py:306`). So nothing changes yet; the backups run as before.
- **The notice:** after 6 hours of waiting, then every 24 hours for as long as it waits, with the true number of hours.

**The owner's words that govern it** (2026-12-24, 6:51 PM, as the review request quotes them): "Yes. Approve temporary backup deferral while an unreleased draw exists. [...] Preserve the last successful backup. Defer when a draw is pending or its release status cannot be determined. Use existing synchronization mechanisms to prevent an unreleased draw from entering the backup during collection. Resume normal backups following release. Notify me if backup deferral becomes prolonged. [...] Implement the smallest reliable solution and move on."

## Reviews

Built by Codex. Claude attack l153a on the first build: BREAK 2, GAP 7, NIT 4; both breaks fixed. Gemini R1 in Beta's place: Q1 and Q3 no objection; Q2 (a closed torn line made it wait for ever) and Q4 (the count of the wait, the hours in the notice) objections called LIVE, closed by the lead. Last read s830a: BREAK 0, GAP 1, NIT 4, install: yes.

## Limits

- **Of the attack:** if a stage is killed before it writes its candidate pointer and the whole `predictions/` folder is then deleted, that draw's file can still get into a copy.
- **Of s830a:** it ran with stand-ins for ssh, rsync, git and the notice, on the Kamrui and not on VM101, with releases imitated.
- **Of Gemini's review, not closed:** if the clock ran ahead during a stage that broke off, the file it left keeps the backup waiting until somebody moves it away; the notices tell him.

## G1, open, not live

If the release record calls a version `withdrawn` or `pending_root`, its file is still in the top folder, and its name is older than the released one, the backup copies that file. No program on main writes such lines (`utils/dataset_release.py:21-23`). The change is four lines, `records/smallest_change_G1.diff`. **They go in with the first program that writes `withdrawn` or `pending_root`, before that program runs.** The price: the backup then waits until somebody moves the withdrawn file away.

## What lands

18 paths, all documents but one test file; list and sums in `landing_paths.txt`. None is landed by hand.

- **The whole backup script does not land, masked or not.** The request names five files in `docs/drafts/m1_item8a_defer3_20261224/`: `tfm_state_backup.diff`, `tfm_state_backup.sh`, `READY_lx08.md`, `delta_since_lt08.diff`, `ATTACK_l153a.md`; `tfm_state_backup.sh` holds the whole script and stays out. The attack is here in `records/`. The diff here is the installed one, made after the review, so the request's line numbers do not fit it. `READY_lx08.md` was given but is not on the brief's list; the delta was not given.
- `records/item8a_backup.sh` is a record: it needs files of the lead's inbox and does nothing from here.

## For the lead before landing

1. **The test file:** the lead took the three lines on 2026-12-25. Under plain pytest its 18 tests skip and say why; run with the script they are the same 18 tests as before.
2. **The ledger:** the one line of `ledger_line_i8a.txt` goes last in `docs/exchange/GEMINI_LEDGER.md`, once.
3. **The to-do:** `python3 -I todo_edit_i8a.py docs/TODO_CONSOLIDATED.md <new file> --date <day> --prev <hash of the landing before> --final`, then put the new file in its place.

Replaced (s863a, from s862a): `todo_edit_i8a.py` for `todo_edit.diff` and `ledger_line_i8a.txt` for `ledger_edit.diff`; both diffs were made on `e08f9ba` and are refused on main now. Nobody has attacked the script.

Nothing here measures hit rate.
