VERDICT: NOT CLEAR
ROUND 2 CHECK: holds

Base eb11b1b902b2fcd89317cd3c74960e6df0755d99 (checked first). s620a wrote neither the draft nor the package. Read-only; no suite was run. Nothing here measures hit rate.
**Why not clear:** the draft describes round 1 only, says nothing has been run on `eb11b1b`, does not make B166 a condition for switching on, and has two open marks. No fault was found in the package. Edits 1 to 16 are needed; 17 and 18 are advice.

## Edits (D = line of the draft)

1. **D3-8:** delete the block once its items are done.
2. **D38**, add: `B186 (:452, the G-NONSCREEN re-pin)`. **After D50**, add: `| Round 2: B161's line registered by text in tests/test_discovery_boundary.py | NEW (test only); the method is ALREADY RECORDED (c265d3c, row B186) |`
3. **D58**, new text: `- **Base commit:** eb11b1b902b2fcd89317cd3c74960e6df0755d99 (main). The package is package_b161_r2.diff: round 1, built on 9f3db39d86c9fb0d4250f2431c773d5e0c65ec4f, plus the test-only round 2.`
4. **D59**, old `git apply --check package_b161_r1.diff`, new `git apply --check package_b161_r2.diff`. The rest of the line is true.
5. **D60**, new text: `- **What was run where.** The counts under "Evidence" are on 9f3db39 plus round 1, or on 7e99095 for the first build. No .py file differs between those two commits. Runs on eb11b1b are under "Round 2 and the landing proof".`
6. **D61:** fill in the clone path. The clone is `eb11b1b` plus `package_b161_r2.diff`, uncommitted (git tree `25b9a6e064fd953f9b1b451ff67dcbb225a30530`).
7. **D64**, old "after `package_b161_r1.diff` on `9f3db39`", new "after `package_b161_r2.diff` on `eb11b1b`".
8. **D68**, new row: `| prediction_generator.py | 111/3 | 2150 | 16dd95680f8c2a9616fb07ac59265f20590e8e66dcfcffcebb2eb1d1f113ebce (on 9f3db39: 2132 lines, c04c85cee153685842fa92fd3dd36cb6d180759d52cd321611c1073db2939829) |`
9. **After D73**, new row: `| tests/test_discovery_boundary.py (round 2) | 44/2 | 2508 | f409b1fed71bec7fac1c40c2d929c1160feddfdc474fa430beff0ed4f988dd87 |`. **D75**, old "lists all six files", new "lists the six files of round 1". **D95**, old "have the hashes in the file table above", new "have the hashes in the file table above (for `prediction_generator.py`, the one on `9f3db39`)".
10. **D81**, replace with these rows, and put the READY row after D87:
    - `| package_b161_r2.diff (the whole change: this is what you review) | e910393fd47db5724158d392ea659e56aea4c151a459afeb4994d0ef33209858 |`
    - `| r2_only.diff (round 2 alone, one test file) | e7cb424280f756413ddf32281bc05df4c3666954cb3f07594c5c58d3fa4e85a5 |`
    - `| package_b161_r1.diff (round 1) | d8c1f897b12801d0b34bbd9920e6071cfa422fedebe4fc074d31c6e8235403df |`
    - `| READY_b161_fix2.md (s616a) | 26918f3830071395bc4d925b52186d064bcd8d51194289c83cf0780e5fe1b74e |`

    D77's "All 13 inputs" then needs the new count. Add this verdict's row from its `SHA256SUMS`.
11. **D97**, add at the end: `Round 2 (s616a, a Claude agent) changed one test file. s620a, a Claude agent that wrote none of it, checked it by reading: it holds.`
12. **D101**, new text: `Line numbers are in the tree after package_b161_r2.diff on eb11b1b.` Then add 18 to these `prediction_generator.py` numbers:

    | D | Old | New |
    |---|---|---|
    | 105 | 1553-1556, 1562-1563 | 1571-1574, 1580-1581 |
    | 106 | 1639-1683, 1667 | 1657-1701, 1685 |
    | 107 | 1609-1636 | 1627-1654 |
    | 108 | 1727, 1758, 1728-1731 | 1745, 1776, 1746-1749 |
    | 153, 155 | 1631; 1659 | 1649; 1677 |
    | 235, 247 | 1667; 1553-1556 | 1685; 1571-1574 |

13. **D138-139**, new text: `**B161 lands switched off. What must hold before it is turned on (owner, 2026-12-22):**` and `- Rows B203, B204 and B166. RF:4983 names B203 and B204; <RF line for B166>. B203 is <one line>. B204 is <one line>. Neither is on docs/TODO_CONSOLIDATED.md at eb11b1b.` The rulings extract I read ties the switch-on to B203 and B204 only, so the B166 source must come from you.
14. **D142**, state the order. RF:5004 and D142 say B161 is refitted after B166, but this package is being proved before B166. If B161 lands first, new text: `- Landing order (note P5, RF:4574): B161 lands first and B166 is refitted, <ruling line>. RF:5004 had said the reverse.` Change **D226** to match.
15. **D205:** delete it (the proof is running) and paste the section below after it. **D197 and D209:** the `test_hash_fields_b7_b9_b10_b11.py` result is still PENDING. Fill in both, or send with the PENDING line in plain sight.
16. **D221**, add (a READY fix 1 limit the draft leaves out): `If Chapter 13 starts in a folder without prng_analysis.db, nothing is written back and one line is logged per cycle. This matters once the switch is wired into WATCHER's loop, which starts it in the workspace root.`
17. **After D247** (advice): `**Q9. Round 2.** Does the registration in tests/test_discovery_boundary.py (:1237-1238, :1861-1883) accept B161's one line and nothing else? Does _nonscreen_live leave every older mutant's check as it was?`
18. **File name** (advice): drop `_DRAFT` and end it with a topic, as `RELAY_PROTOCOL.md` section 2 asks: `X-B161-SEALED-WRITE-BACK_R1_ALPHA_REVIEW_REQUEST_<topic>.md`.

## Text to paste after D205 (check 6)

Fill in every `<...>`. `PROOF_NOTE.md` gives a count of finished lines, not their results, so the text claims none.

> **Round 2 and the landing proof.**
>
> - **Round 2 is tests only** (s616a, a Claude agent). `tests/test_discovery_boundary.py` compares three Step 1 files with an old commit plus a list of registered changes. B161's one line in `window_optimizer_bayesian.py` (`:1539`) was not registered, so gate G-NONSCREEN was red. Round 2 registers that line by its exact text, between its two neighbours, once. It adds three mutants: the line changed by one character, an extra line beside it, an extra line elsewhere. No production file changed: the five production files are byte for byte those of round 1.
> - **Run by the builder on the Kamrui:** all 28 gates, one at a time, pass. Q2e, W4 and the three new mutants are detected. The other 81 of the 86 mutants were not run there.
> - **Checked** by a Claude agent that did not write it (s620a, by reading): it holds. That check and the VM101 rerun of the file are in the proof record, `<path>`. VM101 rerun with round 2: `<gates of 28, mutants of 86, sentinel>`.
> - **The landing proof** runs on the Kamrui on `eb11b1b` plus round 1, NEW only, one file at a time, each with a 4 GB memory limit and no swap. The list has 74 lines; 42 were done at 9:30 AM on 2026-12-23. Result: `<passes, reds, and which reds are also red on BASE>`.
> - **One file was stopped at the 4 GB limit there:** `tests/test_discovery_boundary.py`. That is neither a pass nor a red. Rerun alone on VM101, it was red with round 1 (G-NONSCREEN; 82 of 83 mutants) and green on `eb11b1b`. This is the red that round 2 answers. The file runs on VM101 only from now on.

## Answers

1. **Base and marks: base yes, clone no.** D58 names the base; D61's clone path is empty. No mark is spelled `[LEAD: ...]`. Open marks: the checklist D3-8, PENDING at D4 and D209, the path at D61. `git apply --check package_b161_r2.diff` on `eb11b1b`: rc 0. Round 1 then `r2_only.diff` gives the same tree as round 2.
2. **Hashes: yes, all real.** I recomputed the six file hashes (`prediction_generator.py` on both commits) and all 13 records. Ten records are not in my inputs; I hashed the copies in `~/s600a_inputs/`. None is left unchecked. D81 is round 1's sum (edit 10).
3. **Cited lines: yes.** Every code line cited for the package's files is right, with the draft's own "add 18" rule, as are the lines in `watcher_loop.py`, `pool_contract.py` and `window_optimizer_integration_final.py`. RF lines were checked against the lead's extract only.
4. **Limits: mostly.** L1 to L10, F4 to F6 and N1 to N5 are there in plain words; one is missing (edit 16). Switched off: said (D1, D122). B203 and B204: said (D139). B166 as a switch-on condition: **not said**; D142 treats it as landing order only (edit 13).
5. **Reopens a ruling: no.** Q2 (P2), Q5 (P7), Q6 (P6, P8) and Q7 (P1, P5, P11) ask whether the code does what was ruled, not whether the ruling is right. The nearest is Q2's "Is stated limit 4 ... correctly a limit?"; it concerns a hand-made field, which P1 to P12 do not decide.
6. **Round 2 and the proof:** text above.
7. **Form: yes.** `## Prior record` comes first after the title, with searches, documents, labels and what was not searched. I repeated nine of its term searches: same counts. Yardstick kept. The thread is new: no line in `LEDGER.md` or `DEFERRED.md`, no file in `docs/exchange/`; R1 is right.
8. **Round 2: holds,** by reading.
   - **B161's line only: yes.** `_strip_b161` (`:1868`) needs the exact three-line text exactly once, removes only the middle line, and the gate then requires full equality (`:1240`). B161's diff to that file is that one line.
   - **Keyed to a missing commit: no.** The registration is text. The five commits in `_NONSCREEN_HUNKS` all exist.
   - **Mutants: yes.** L1 and L2 break the three-line text; L3 leaves it whole and is caught by the equality check. All three red at `NS-text`. `_nonscreen_live` gives the mutated text only to a mutant credited to `NS-text`; only L1 to L3 are, so older mutants are unaffected.
   - **Two consequences:** the test and B161's line must land in one commit, and B166 will need its own registration if it changes one of the three Step 1 files outside the guarded blocks.

**Not checked:** the ruling file itself, VM101, the running proof's folder, and any test result (all taken from the reports). One command was denied, apparently because it named the relay script; I did not read that script, and edit 18 rests on `RELAY_PROTOCOL.md`.
**Scratch folder:** `~/s620a_scratch/` (one clone; can be deleted).
