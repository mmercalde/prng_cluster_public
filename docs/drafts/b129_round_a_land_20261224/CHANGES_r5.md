# CHANGES r5: READY r4 (s749a) to READY r5 (s760a), 2026-12-24

Source of every correction: `ATTACK_s756a.md` (A1, A2, A3, N1, N2, N3), in the attacker's own sense. No line of either package changed. Old text is s749a's READY r4, `READY_round_a_r4.md` in this folder (its sha256 is in `SHA256SUMS`).

## 1. The opening

**Old:** "Q1 is fixed: a safety halt read just before Step 1 leaves an approved request pending when nothing was done, and `--approve` exits 4. All seven faults now turn a test red. Two related halts still use up the approval (L21, L22). They stop at main's check at the top of the loop, which this job did not change. Nobody but the author has attacked this change. The switch stays off."

**New:** "Round A's two packages, after fix round 2 of 2. Attacked after that round by s756a, which wrote none of it: "BREAK 0, GAP 3, NIT 3." With the switch off, s756a found no difference in 420 cases. A safety halt read just before Step 1 leaves an approved request pending when nothing was done. Three things stay open, and they are stated below as limits, in the attacker's sense: an approved request is still used up after a step skipped as fresh and a halt, on main today and with loop-back on or off (L21); a step that ran can be counted as "nothing was done" (L24); and three faults in the changed lines turn no behaviour test red (L25). The switch stays off."

Why: s756a's attack; "two related halts" was too narrow (A1, N2), and "All seven faults now turn a test red" is true of s731a's seven, not of s756a's X1, X8, X11 (A3).

## 2. The base (s756a N3)

**Old:** "Base: c7f34e3ba1830764c59b691a24e822f14e24f060, then B119's four diffs. base c7f34e3, main c7f34e3 (the worktree's HEAD; main itself was not read). Between `b7c5e93`, which Beta reviewed, and this base only `docs/exchange/` files changed."

**New:** "Base: 6f70b93c201bb898f055499b6dd2f2122d0befb3 (main, which holds B119). base 6f70b93, main 6f70b93 (...). r4 was built on `c7f34e3` plus B119's four diffs; s756a attacked it on `231006a` plus the same four diffs. Between `231006a` and `6f70b93` two commits landed: the fetch transport (`c33d31d`, no file of this package) and B119 (`6f70b93`). On `6f70b93`, A-G then A-W apply with no offset and no fuzz, and the other order gives the same tree; the 11 files equal byte for byte the 11 files s749a recorded and s756a tested (...). The hand-landed diff gives the same two files."

## 3. Files and order

**Old:** "Order: B119's four diffs, then A-W and A-G in either order."

**New:** "B119 is on main, so B119's four diffs are no longer applied first. The launcher is landed with or after the witness script; the landing set lands all 11 files in one hand commit." The row for `delta_since_s727a.diff` is dropped from the table (it stays in s749a's folder; it is not part of the landing).

## 4. L21 (s756a A1)

**Old:** "**L21.** Step 0 is skipped and the halt is seen at the top of the loop, before Step 1: nothing ran, but the request is archived as failed. Main's line `:4612` asks whether the loop reached a step, not whether it did work."

**New:** "**L21 (corrected from s756a A1).** An approved request is used up although no child was started, when a step of the request is skipped as fresh and a safety halt is then seen at the top of the loop, before the next step. [...] [the table: Step 0, request 0 to 3; Step 2, request 2 to 3; Steps 2 to 4, request 2 to 5: lost with loop-back on, lost with loop-back off, lost on HEAD without the package] **L21 is on main today and does not need loop-back.** s727a has it too. The column "HEAD without the package" was run with loop-back off only. Cause, by reading: [...] `if not step_started` (`:4612`), and `step_started` is set once the loop reaches a step (`:4642`), whether or not the step started a child. Evidence: [...]"

## 5. L22 (s756a N2)

**Old:** "**L22.** The window's WATCHER died before judging it, and a halt appears after the lookup. The window is noted as failed, no step runs, the top of the loop sees the halt, and the request is archived as failed."

**New:** "**L22 (corrected from s756a N2): three forms.** [...] (a) the window's own survivors were enough but nothing judged it: the window is noted as failed and the top of the loop sees the halt; (b) too few survivors: no such note is written, and the request is still used up; (c) a failing safety check and no halt file: WATCHER writes the halt file and sends a CRITICAL text, and the request is used up. **L22 needs loop-back on.** Its code came with B109, which is on main. s756a did not run L22 on HEAD without the package."

## 6. "What is left" (s756a A1, last point)

**Old (row L18 of "Limits that changed"):** "Closed for the new read. What is left is L21 to L23"

**New:** L18 stays closed for the new read. Added: "**N3a (restates N3 of r3 for this route).** A Step 0 child that cannot be started also uses up the request: by run, exit 1, archived, halt file written (s756a). So "what is left" after fix round 2 is L21 to L25 and N3a, not "L21 to L23"."

## 7. The proposed condition (s756a A1)

**Old ("For the lead to decide"):** "**Should L21 and L22 be closed too?** I left them because the brief limits this job to the new read and says no other line changes. Both would probably close with one condition at `:4612`: `if not step_started or (_lb and not any(_lb["work"].values())):`. This is not built and not tested, and it changes a line of B143. This was the last fix round, so building it needs the owner's word; otherwise they stay limits."

**New ("The condition proposed in r4, and what it would not close"):** "r4 proposed one condition at `:4612`: `if not step_started or (_lb and not any(_lb["work"].values())):`. It is not built and not tested, and it changes a line of B143. By reading only (s756a): `_lb` exists only when loop-back is on and the request's range includes Step 1 (`:4588-4594`). So it would close L21 for a skipped Step 0 with loop-back on, and L22. **It would not close L21 with loop-back off, nor any request that starts at Step 2 or later.** It would also carry L24 (A2) to the top of the loop. Both fix rounds are used; building any of this needs the owner's word (proof routine item 4: fix, or state as a limit)."

## 8. New limits

**Old:** none (r4 had no A2, A3 or N1).

**New:** L24 (A2: a step that ran counted as "nothing was done", run twice; made-up file; no program found that writes one; the real `results/` folder not looked at), L25 (A3: X1, X8, X11 change approvals with every behaviour test green; X7 caught only by `s478a`; X9 no effect found), N9 (N1: the person is not told, test mode only). Full text in r5, "Limits".

## 9. Switch off and tests

**Old:** s749a's 28 of 28; s749a's test table.

**New:** the same, plus s756a's 420 cases with 0 differences (control: 66 of 84 differ), and s756a's runs beside s749a's in the test table, with the 83 reds of the two old attack files named as the same as s727a's.

## 10. Next

**Old:** "An attack by someone who did not write this (`DELTA_FOR_ATTACK.md`). The to-do row text in `READY_round_a_r3.md` still stands."

**New:** "For the owner" (one list: L21; L24, L25's approval effects and L22 to row B129's list "before switch-on" as items (15) to (17); N9) and "Landing" (the landing set and the record folder; Beta's review by name; the three attacks). The to-do row text of `READY_round_a_r3.md` (the other worker-kill lines of `gate12_launch.sh`) still stands; it is not in this landing's to-do edit (see the landing set's report).

## Kept word for word

L1 to L17, L20, N3 to N5, N7, "One difference from the base", and r4's rows for L18, L19, N8, "Silent stop", the switch-off comparison and the ruling line 4478.
