# Report s851a: item 26, the landing set made anew from l177a

**Brought up by the lead, 2026-12-25, 5:10 PM, on `53f2404`:** l186a's lines are in the package (/home/michael/tfm_inbox/vm/lead_20261224/mk_i26_on53.py); the attack on l177a is done (l182a), so point 2 below is closed. 41 paths now. The rest of this page is s851a's text of 2:49 PM.

**Brought up by l223a, 2026-12-25, on `c6ed5ce`:** each vote is compared with the draw at its place in time (READY, "Each vote is compared with its own draw"); package, to-do diff and sums made anew. 42 paths now.

**Brought up by l225a, 2026-12-26:** the read of l223a's lines is in `records/`; READY, HAND_LANDING, both lists and the sums are brought to it, the package is unchanged. 43 paths now.

## Prior record

Searches, on `534cc49` and in `~/s851a_inputs/in`:

- `grep -rlE 'ITEM26|item 26\b|retrain_check|retrain_swap' docs`: 25 files (to-do list, `WATCHER_POLICIES_REFERENCE.md`, records of items 9, 25, 25 part b, 54 and the card fix); names only. The same over `PROJECT_FILE_CATALOG.md`, `TB_RULING_*` (with the requests), `PROPOSAL_*`, `CHAPTER_*`, `*_AUDIT.md`, `BACKLOG.md`, `LEADS.md`: no hit.
- `grep -rn 'B235\|B236' docs --include=*.md`, and row B235 in main's to-do list: none.
- Read: `READY_l177a.md` and its delta, the old set, Gemini's review, rows B129 (in part), B225, B233.

| Item | Label |
|---|---|
| The package, its numbers, findings and limits | ALREADY RECORDED (`READY_l177a.md`, `READY_l169a.md`, `ATTACK_l162a.md`, `ATTACK_l166a.md`) |
| One training, the judged files go live, the floor alone without a live model | CHANGES A RULING, by the owner himself (2026-12-25 1:44 PM), for synthetic practice |
| This set, row B235, points 1 to 5 below | NEW |

Not searched: hosts, the ruling files in `logs/`, the SER8 archives, the private repository.

The owner, 2026-12-25, 1:44 PM, from the brief: "Compare the candidate against the actual incumbent model using identical evaluation data and conditions. Ensure the final model entering operation satisfies the approved safeguards. Passing a trial model of the same family is not sufficient by itself. Where no incumbent exists, apply the existing absolute minimum threshold. If comparison cannot be completed reliably, retain the incumbent."

## Done

- First command: `534cc49`. Input sums: no fault. `534cc49` plus the main diff gives exactly the to-do list of `ee19d38`.
- On it the old package and then the correction apply without a shift. The tree is the same, file for file, as with `package_l177a.diff` alone. That file was made on the same versions of the changed files as `ee19d38` has, so it **is** the new `package_i26_land.diff`, byte for byte. Nothing was refitted.
- `todo_edit.diff` applies on `ee19d38`. The script was also tried on two made-up lists with another landing on top, one with item 59's hash filled in already and one without: both work.
- No test, pipeline step, training or GPU job was run. `scripts/todo_landing_check.py`: only `--help`; it compares a git checkout with a commit and cannot look at a trial tree.

## What the lead must know

1. **Gemini's Q2 is not closed whole.** Its two main parts are. The third is open: four files are missing in the recipe (`agents/retrain_swap.py:41-48`; READY, limit 1). It weighs less now, because the live model votes itself. Four smaller findings (5 to 8) and half of finding 4 are open too, as limits.
2. **No agent has attacked l177a.** The attack l162a, the read l166a and Gemini's review are all older. `READY_l177a.md` itself asks for an attack by another agent before the landing.
3. **Row B225 (5), (6), (7):** closed, by reading the lines and tests; the planted faults of (5) are l177a's report.
4. **The defaults test is still valid.** l177a changes no line of Step 5. It does change `agents/retrain_swap.py`, which Step 5 loads, but not the functions that Step 5 uses.
5. One file was missing in the proof list: `tests/why_flags_mutants.py`, now line 108.

## Open

`@DATE@` (5 places in `todo_edit.diff`), `PROOF_RECORD.md`, and the full sha of `ee19d38` for READY's `Base:` line; the inputs have only the short one. `ref/`, `exchange/` and `records_gemini/` in this folder are sources, not landed from here. Nothing here measures hit rate.
