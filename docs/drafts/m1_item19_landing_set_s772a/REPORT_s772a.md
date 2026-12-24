## Prior record

**Searches run** (task s772a, 2026-12-24, worktree HEAD `36c0a3b`; the first command `git rev-parse --short=7 HEAD` returned `36c0a3b`):

- S1 `git grep -n -E '\bB176\b|item 19\b|ITEM19|X-M1-ITEM19|outcome-known-setup|_is_known_empty' HEAD -- docs/PROJECT_FILE_CATALOG.md 'docs/TB_RULING_*' 'docs/PROPOSAL_*' 'docs/CHAPTER_*' 'docs/*_AUDIT.md' docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md`: five lines in `docs/TODO_CONSOLIDATED.md` (`:38`, `:473` B176, `:480` B183, `:502` B205, `:891`). B176 and B183 read in full.
- S2 `git grep -l -E 'ITEM19|ITEM7|item 19\b|B176' HEAD -- docs/exchange`: 36 files, read by name only; no Gemini file among them.
- S3 `ls docs/exchange/to_gemini docs/exchange/from_gemini`, last rows of `docs/exchange/GEMINI_LEDGER.md`: no X-M1-ITEM19 or X-M1-ITEM7 on main; last row X-B179-FINAL-GRADE-TARGET (`d1ec02e`).
- S4 `/bin/grep -n '^| B176 \|^| B183 \|^| B129 \|^| B22[3-6] ' docs/TODO_CONSOLIDATED.md` and the top 14 lines; `git show 36c0a3b -- docs/TODO_CONSOLIDATED.md` for how the last landing wrote its top line and filled a landing hash.
- S5 `scripts/owner_land.py:1-60`, `:84-93`, `:328-367`, `:520-550`; `scripts/gate12_parity_gate.py:174-185`.
- S6 in a `git archive 36c0a3b` tree with Package A: the proof-list greps given in `PROOF_LIST_i19.md`.
- Inputs: `~/s772a_inputs`, `sha256sum -c --quiet SHA256SUMS_lead` **exit 0, all 14 OK.**

| Item raised here | Label |
|---|---|
| Package A lands; the set-up module waits | ALREADY RECORDED (advisor 2026-12-24 9:49 AM, as the Gemini request gives it; row B176) |
| The condition, GAP-1, GAP-2, GAP-5 K8, NIT-5, NIT-6, READY_lf19's two sentences | ALREADY RECORDED (`ATTACK_l049a.md`; the request, "Stated limits"); NEW to the master list |
| Gemini's Q5 and three findings, each true at its line | NEW |
| Gemini cites READY_lf19's sentences at `:65`, `:72`; they are at `:90`, `:94` | NEW, records only |
| The two Gemini ledger lines collide on context; item 7's goes first | NEW, records only |
| Item 7's request cites a records folder that is not in this set | NEW, for the lead |
| One proof-list search refused by the permission check | NEW, stated below |
| Anything that changes a ruling | none |

**Not searched:** the host beyond this worktree, the Kamrui, SER8, the rigs, the private repository, `logs/`, project files outside the repository, l023a and every probe and log of the builder and the attacks, item 7's package and records, the U4/U7/U8 designs, the 36 exchange files of S2 beyond their names, and the test files that name the Gemini ledger or relay (refused, below).

## What was done

1. **The package.** `package_i19_land.diff` = lf19's `package_a_lf19.diff`, byte for byte. On a `git archive 36c0a3b` tree: `git apply --check -v --whitespace=error` passed, 15 hunks, no offset. After `git apply`: `scripts/outcome_known_backfill.py` `cdb2a447…`, `tests/test_b183_reader_survey.py` `33069b88…`, `tests/test_k4_outcome_known_backfill.py` `6c891689…`, equal to READY_lf19, the Gemini request and the attack. The set-up module and its test are absent from the tree, as intended.
2. **`READY_i19_land.md`.** Who built (Codex cx-lh19, cx-lf19), attacked (Claude l023a, l049a) and read (Gemini X-M1-ITEM19 R1). The condition at the top of the limits, word for word, then GAP-1, GAP-2, GAP-5 K8, NIT-5, NIT-6 and READY_lf19's two sentences, one plain sentence each. Gemini's Q5 and its three findings as test-only suggestions, not taken.
3. **Gemini's three findings, read at their lines in the package tree: 3 of 3 true.**
   - Finding 1: `tests/test_k4_outcome_known_backfill.py:230-231` are one-line headers only; `:247-252` touch only the floor log.
   - Finding 2: `:456-457` checks fields of whatever lines exist, so an empty file passes that check.
   - Finding 3: `tests/test_b183_reader_survey.py:177-181` compares two answers and "ok" but not the target list.
4. **`todo_edit.diff`** (on `36c0a3b`, applies, result sha256 `40c55dc8…`). Three hunks:
   - top: a new "at this commit" line for this landing; the previous one becomes "at `36c0a3b`";
   - row B226: "DONE this commit" becomes "DONE `36c0a3b`";
   - row B176: "OPEN, not built." becomes "OPEN; part 2 Package A LANDED this commit, the rest of part 2 not built", and a dated note says what landed, what waits (the set-up command and its preflight, the set-up-required check, the command's tests, the B129 step, the three stubs, the set-up module), the condition, the limits and Gemini's suggestions.
   - **No new row.** Every limit has its home in row B176.
5. **`PROOF_LIST_i19.md`:** 29 lines. A: 6 test files that import or name a changed path. B: 14 from `docs/PROOF_CORE_LIST.md`. C: 9 that name the to-do or its check. Forms, machine, git use and fixed paths found by grep for each; the files not run are listed.
6. **`landing_paths.txt`:** 19 paths in three commits (B1 item 7 exchange, B2 item 19 exchange and records, A the landing). `scripts/owner_land.py` allows all 19 in manifest mode; by hand 0. B1 and B2 are outside its exchange mode (Beta files only).

## The exchange

Byte copies, hashes as the ledger lines record:

- Item 19: `exchange/to_gemini/X-M1-ITEM19_R1_ALPHA_REVIEW_REQUEST_header_only_reader.md` (`a77368fb…`), `exchange/from_gemini/X-M1-ITEM19_R1_GEMINI_REVIEW.md` (`6120a454…`), `exchange/gemini_ledger_i19.diff` (the relay's line). Its records folder, `docs/drafts/item19_gemini_r1_20261224/`, cited by the request with three files: copied to `records/item19_gemini_r1_20261224/`, all three hashes match the request's table.
- Item 7, second thread: `exchange/to_gemini/X-M1-ITEM7_R1_ALPHA_REVIEW_REQUEST_release_safe_preview.md` (`117a18a8…`), `exchange/from_gemini/X-M1-ITEM7_R1_GEMINI_REVIEW.md` (`2b6dcf54…`), `exchange/gemini_ledger_i07.diff`. Q3 is fixed in a last round, owner 10:27 AM; Q2 is a stated limit.

**Both ledger lines on `36c0a3b`, one after the other.** Each relay diff alone applies on HEAD. Applied in sequence they collide: both add their row after the X-B179 row, so the second fails on context. Item 7's review is earlier (10:17 against 10:38), so it goes first:

- `git apply exchange/gemini_ledger_i07.diff`: applies; ledger `b988c883…`.
- `git apply exchange/gemini_ledger_i19_after_i07.diff`: applies; ledger `bb843a05…`. This diff is the item 19 line with the item 7 row as context; its added line is byte-identical to the relay's (`cmp` exit 0). The ledger then holds exactly the two new rows after X-B179, in that order.

## Refused step

The first proof-list search, a combined command that also looked for test files naming the Gemini ledger or the Gemini relay script, was refused by the session's permission check (its text named the relay script). Per the brief, that part was not retried another way. The A and C greps were run on their own, without that part. The group of test files naming the Gemini ledger or relay is therefore not in the proof list.

## Checks a finisher makes before landing

See READY, "Landing order and what to check first": the `git diff --stat 36c0a3b M` over the code files, `git apply --check -v` with no offset, the three hashes, the to-do refit, the ledger refit if item 25's Gemini line lands first. U4 may touch K4's stubs.

## Memory, runs, cleanup

No test, no repository program, no python file of the repository was run. My own text script (`todo_edit.py`, in `/tmp/s772a_work`) wrote the to-do copy. No memory kill. Trees and scratch: `/tmp/s772a.*`, `/tmp/s772a_work`, `/tmp/s772a_*` files, all removed at the end and checked gone.

Nothing here measures hit rate, and nothing is judged by whether a seed is found.

## Files in `docs/drafts/m1_item19_landing_set_s772a/`

| File | What it is |
|---|---|
| `READY_i19_land.md` | The READY for the landing |
| `PROOF_LIST_i19.md` | The targeted proof list, 29 lines |
| `landing_paths.txt` | 19 paths, three commits |
| `package_i19_land.diff` | Package A, lf19's bytes |
| `todo_edit.diff` | The to-do edit on `36c0a3b` |
| `REPORT_s772a.md` | This report |
| `exchange/` | Item 19 and item 7 request, review and ledger diff; the item 19 line rebuilt to follow item 7's |
| `records/item19_gemini_r1_20261224/` | The three records the item 19 request cites |
| `SHA256SUMS` | Every file above |

## Open for the lead

1. **Item 7's records.** Its request cites `docs/drafts/item07_gemini_r1_20261224/` (four files: `package_lg07.diff`, `delta_since_lf07.diff`, `READY_lg07.md`, `ATTACK_l050a.md`). They were not given, so B1 lands a request whose cited records are not in the repository, unless they come with item 7's own landing.
2. **The refused search** (test files naming the Gemini ledger or relay): whether that group is needed for a ledger-only documents commit.
3. **Order with item 25's exchange.** If its X-M1-ITEM25 line lands first, both ledger diffs here must be refit (READY, step 3).
