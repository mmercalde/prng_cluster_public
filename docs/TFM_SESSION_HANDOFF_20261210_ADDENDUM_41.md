# TFM session handoff 2026-12-10, addendum 41

Written 02:25 PST, 11 Dec 2026. Michael is asleep. Follows addendum 40; where they differ, this governs.

## Three agents finished (reports read in full by the lead)

**s241a, B109: the red test is green again.**
- One file changed: `tests/test_why_report_flags.py`. It now accepts B109's 794 added lines in `agents/watcher_agent.py`, read from the package's patch file `watcher_agent_s216a.diff`, pinned by sha256. **That patch file must land with the package** or the test goes red.
- Results: new test on package 32 passed; on plain main the argv test passes; `tests/why_flags_mutants.py` 25/25; B109 file 219 passed; nine argv mutants all caught.
- B109 adds one line in `run_step` (`agents/watcher_agent.py:2950`, stores the search id); command building `:2997-3074` equals main. With the switch on, `run_pipeline` may settle an unfinished window instead of running Step 1 (`:4346-4347`); ships off.
- Four Beta-reviewed files unchanged (hashes checked before and after). **The test edit is outside the bytes Beta reviewed.**
- Note `docs/drafts/watcher_b109_20261210/FIX_s241a.md` in worktree `20261211-012515-s241a`.
- **Landing set for Michael (not staged, not landed):** the four package files + `tests/test_why_report_flags.py` from s241a + the docs folder including `watcher_agent_s216a.diff`, `PROOF_s234a.md`, `FIX_s241a.md`. The lead has NOT rerun the full fresh-copy proof with the test edit; only the touched suites were rerun.

**s232a, one-dataset attack (R1 builder + R3 Step 3 guard): ready for Beta, nothing high.**
- The gap proven on main is closed (exit 3, no ssh, no scp, no job). No form of the two history arguments got other draws past the guard. Default mode equals main in 24 of 27 cases; the other 3 stop on both sides. Builder writes the same bytes as Step 1.
- F1 (medium-low): the hash record can be false, without warning, if a second start replaces both default files and ramdisk copies. F2 (medium-low): if the train file changes while jobs run, Step 3 warns and still ends "VALIDATION PASSED".
- Of s203b's 132 tests: 104 pass, 14 fail only because the dataset hash is now required, 14 for other reasons (12 wiring, 2 where the test is wrong). 9 of 33 mutants survive the builder suites.
- Report `docs/drafts/one_dataset_b2_20261210/ATTACK_s232a.md` in worktree `20261211-012519-s232a`. Real rigs not tested.

**s242a, REV9 check: not fit to go to the owner as is.** Beta's text is in word for word (no deviation), no ruling changed. Seven must-fix in Alpha's connecting text and gates (M1 receipt holds no target or arm; M2 nothing says how a segment's order is proved; M3 evidence record tied to nothing; M4 line 1448 still contradicts Beta Q10(b); M5 four new gate cases have no expected result; M6 U0 cannot pass gate 1992 when due; M7 "proved absent" has no source) and eleven should-fix. The Q6 narrowing is judged fair if its cost is stated.

## Launched (inside existing rulings)

| Agent | Since | Job |
|---|---|---|
| s243a | 01:25 | B123 fix round 2 (still running) |
| s244a | 02:20 | Applies s242a's 7 must-fix and 11 should-fix to REV9; documents only; Beta's paragraphs must stay byte-identical |
| s245a | 02:23 | One-dataset: fixes F1 and F2 under the hash ruling H3 (a mismatch fails the step); default mode must stay as main; restates the 14 tests |

## For Michael (cumulative morning list)

1. Land `--exchange X-B94-COMPARE` and `--exchange X-6P2-SCRAPER` after "clear to land".
2. **B109:** land the package plus the one test file and the patch file? The test edit is outside Beta's reviewed bytes. Lead recommends yes, stated in the record. Does he want the full proof rerun first with the test edit (about 2.5 hours)? Lead recommends no: only that suite changed, and it and its mutants were rerun.
3. **B94:** option D? and the `--regrade` line in the package? (lead: yes, yes)
4. **B123 reading:** ruling covers the settings file too, and a settings file with no digest counts as damaged? (lead: yes, yes)
5. **Scraper Q10(b):** does the release wait in the one indistinguishable state, and who reconciles?
6. **One-dataset:** go for its Beta relay once F1/F2 are fixed? (No standing go covers it.)

## Overnight rule

Land nothing, send no relay. B94 build not started. Next check about 03:10.
