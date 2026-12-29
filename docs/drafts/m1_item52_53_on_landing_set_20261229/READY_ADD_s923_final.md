# Items 52 + 53, the draw time in the grader: the package behind its attack (lead, 2026-12-27, 5:56 PM)

`package_item52_53.diff` (`65acc8b9dab2f22a`) on `9691f25` = s923a's package plus the two corrections that attacker s926a tried, byte for byte. It replaces `package_s923a.diff`. `READY_s923a.md` and `ATTACK_s926a.md` stay valid beside this page.

**What changed behind the attack (BREAK 0, GAP 3, NIT 6):**
- GAP 1, fixed: the switch is read by `read_trigger_policy`, the reader that decides real mode from the same file. A policy file reached through a link no longer turns the check off without a word.
- GAP 3, fixed: new test `test_s926a_cut_grade_with_the_switch_on`: a cut grade that goes on keeps the check.
- GAP 2, OPEN, fix or limit, for Michael: only the loop's own grade call makes the comparison. Chapter 13 started by hand on the real ledger grades without it, and such a grade is final. Lead's advice: leave it as a limit; the other way is about 3 lines, the same option in `chapter_13_diagnostics.py`.

**Limits, in addition to READY:**
- A wrong word in the setting (`On`, a bare string) or a lost block is read as off, without a notice. Whoever switches it on looks at the first grade line: with the check it names `draw_time_utc`.
- `draw_times_config` in the sealed block names the file that was read, not what each older grade was checked against.
- The preview before the release does not make the comparison; nothing decides by its words.

**Records READY did not name:** strategy v1.4a, line 94, asks to settle the conflicting activation records once; `X-6P2-SCRAPER` R2 (Beta, line 87) and R3 (Alpha, line 122) call the switch a condition of counting. Michael's answer, 2026-12-27, 2:16 PM: "Activation remains subject to my authorization." The package ships off.

**Run with the corrections (attacker, Kamrui, made-up data):** lane A 41 of 41, the two loop cases, the new test. The other files ran on the package before the two corrections: 897 cases green, no red. The whole `test_loop_real_cycle` runs again in the landing proof.
