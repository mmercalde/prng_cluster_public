## Prior record

**X-M1-ITEM5 · R1 · Team Beta · 2026-12-23 · Before commit**

1. **ALREADY RECORDED — governing material missing from Alpha's search.** I found the checked P1 brief (B) at `~/tfm_inbox/kr/s667a/docs/drafts/m1_item5_gemini_brief_check_20261223/GEMINI_BUILD_BRIEF_item5_r2.md`. Its SHA-256 matches the adjacent manifest, `df6bf7d9a83481d6f4414868518f561de3ffdd3a24d5fff60a71fc16216a91b2`. B:20,110–135,139–156 orders the decisions. B:165,170–177,198–201 explicitly requires fixed refusals and evidence on damaged records and formatted tracebacks. These affect Q4–Q6. Apply the two later corrections at R/fix1/BRIEF_CORRECTION.md:7–15 and R/fix2/BRIEF_CORRECTION.md:5–11. Also missing from the account are M6 in `docs/TFM_SESSION_HANDOFF_20261210_ADDENDUM_25.md:17` and the frozen publication schema, `docs/DATASET_PUBLICATION_SCHEMA_v1.md:49–61,72–82`, given precedence by REV9:50–51.

- I searched the catalog, rulings, proposals, chapters, audits, TODO, backlog, leads, exchange and wider docs for the module and API names, release record, frontier, duplicate names, case and Unicode, staging links, depth, path exceptions and traceback handling. I checked the local owner record, scraper briefs and handoffs, the supplied attacks, fixes and read, and searched tracked Python and shell for callers at the base and on main.
- **ALREADY RECORDED** — route A, grader access, B201 and C25 (`logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:124`, X-6P2-SCRAPER R2 request:44,131, main `docs/TODO_CONSOLIDATED.md:479,520`), the nine limits and the earlier attack notes. **NEW** — the traceback and depth controls, the alias and timing probes, and the specific exception below. **CHANGES A RULING** — none.
- **Not searched** — live datasets, pointers, draws, release records, ledgers, private archives, remotes or other machines. REV10 body **UNAVAILABLE** in the local material I found. I used B for P1 and the C25-matching REV9 in `~/tfm_inbox/scraper_governing_20261222/` for the wider design. I did not infer a REV10 decision from REV9.

## Snapshot

Review clone `~/tfm_worktrees/i5-beta-r1-20261223`, HEAD `665e8b4d3be0a844cdf8df8539c74acdbad36d39`. Initial `git status --porcelain` output

```text
?? docs/drafts/m1_item5_beta_r1_20261223/
?? docs/drafts/m1_item5_p1_20261223/
?? tests/test_dataset_release.py
?? utils/dataset_release.py
```

Main `a682fa7813b356e59945366c622e8768c6f8889a`. Initial `git status --porcelain` output

```text
?? docs/exchange/to_beta/X-M1-ITEM5_R1_ALPHA_REVIEW_REQUEST_dataset_release_guard.md
```

Below, N = `utils/dataset_release.py`, T = `tests/test_dataset_release.py`, W = `scripts/stage_release.py`, R = `docs/drafts/m1_item5_beta_r1_20261223/`, all in the review clone.

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1. Free-form names | NO OBJECTION | — |
| Q2. Other spellings | NO OBJECTION | — |
| Q3. Seven missing cases | SUGGESTION | — |
| Q4. Admission boundary | SUGGESTION | — |
| Q5. Test isolation and evidence | OBJECTION | LIVE — On VM101 all 83 checks of exception text ran with the traceback removed, so the suite reports success without testing the required frames. |
| Q6. Other limits | OBJECTION | THEORETICAL — A custom path object raising RecursionError can escape with its own text, and no current caller supplies one. |

**Only Q5 holds this landing in my review.** Send the narrow test correction to the advisor or owner under the two-round rule. I found no reason to reopen the repeated-name decisions.

### Q1 and Q2

Keep both limits. N:204–208,442–475 checks every object before selecting a schema. I reproduced a refusal of current data for a foreign note containing `README` and `readme`. Narrowing the check to three fields would reverse the corrected rule, including T:1274–1277. W:572–590 builds structured records. The 72-name survey is s710a's evidence (R/read/green_breaks_results.txt:28). For future arbitrary names, an array of name/value entries avoids collisions.

Only the exact top-level fields grant release. I reproduced admission with a zero-width suffix on a second, unknown name beside a real `phase` of `released`. The unknown name alone fails (R/read/probe_results.txt:19–35). A three-field allowlist would reject W:572–584 today. An exhaustive list would couple every writer extension to this reader. Keep the exact field lookup and document the distinction.

### Q3

None of the seven is a landing prerequisite. I exercised all seven on the delivered module and got the intended results. The evidence that mutations survive comes from R/read/break_rules_results.txt:124–133 and green_breaks_results.txt:7–27. I recommend extending existing cases when preparing the first caller, without a new gate.

- Start with S18. Add `released(A), releasing(B)` while a third digest is current and read A. T:1256–1263 covers same-digest intent and another digest's completed release. W:584–590 normally writes the missing sequence across releases. N:475–478 retains A.
- Add S09 and S17 to the record tables, S14 and S15 to T:1357–1377. The current long case ends at 5,001 and the invalid second row is last. N:488–500 checks every row. S13 fits T:865–875 with a link. S10 compares an internal NUL with a literal space (N:206), distinct from deleting it. Keep it as an implementation detail unless that interpretation is retained.

### Q4

**Yes for a recorded digest ahead of the pointer.** I left A current at 2040-01-02 midday and B candidate with that evening appended (T:54–61). A reader was refused B and its ordinary copy, also with only `releasing(B)`. With a closed v1 `released(B)` line, both returned B's exact bytes as `released`. N:625–644 returns before N:659–664. This follows B:120–125,139–144. R/attack1/ATTACK_s692a.md:117 already records acceptance without prior pointer movement. The further consequence is that a release line can override the row frontier even for an ordinary copy.

REV9:1175–1195,1224–1225 states a separate content check. Record the distinction for integration. W:584–590 moves and verifies the pointer before writing the completion line. I also simulated publication between N:608 and N:633. That call saw an older frontier and a newer release, by then published. This is no demonstration of premature access in the normal writer sequence. If the independent ceiling must apply even to recorded digests, check their rows against a consistent frontier and exercise that overlap.

- I found no admission of an otherwise unreleased version under its own name for a reader. A reader never gets the `candidate` classification (N:646–657). With an all-old synthetic candidate whose version name was a symlink to a plain file, the reader was refused the version name but got the plain target as `old_keys`. The grader got that same target as `candidate`. B:130 assumes a new key. W:325–345,351–364 writes a version file with an appended row.
- A staging path refused. A hard link outside staging to the same old-key inode passed as `old_keys`. A late-key link refused. B:115 and N:564–578 protect resolved paths, without tracking every link to an inode. This needs no timed swap.
- I found no additional bypass of the corrected closed-line rules. Damage after a valid release stopped the read. N:438–478 scans through the end, with the two torn-tail exceptions and the foreign-schema rule in B:152–156. W:219–225 uses the tail repair.

### Q5

**Isolation held in the fixed file.** T:83–139,320–340,1518–1535 confines module calls and substitutes the test root. The fresh import at T:377–415 is observed after opening, so it cannot prevent a future import side effect. I saw no live-path opens in the synthetic replay below.

**The formatted traceback check is empty of frames.** T:239–250 formats the exception after `assertRaises` exits (e.g. T:545–550,1457–1460). VM101's `/usr/lib/python3.10/unittest/case.py:228–233` stores it with `with_traceback(None)`. I counted 43 dataset and 40 pointer exceptions at the helper, all with `__traceback__ is None`. In memory I set only the code filename of `check_released` to `ZZFILEMARKZZ.py`. All 39 tests passed. A direct catch showed the marker in the formatted traceback, absent from `str`, and the same helper caught it there. This demonstrates missing evidence. I observed no such leak from the unchanged module in my direct control.

Catch the expected exception inside a small test helper, require a real traceback, format it there and check the existing markers before clearing it. Fail if the call returns. Keep the frame-only marker as a negative control. This implements B:201 using the existing assertions.

**The depth cases also pass for a second reason.** T:574–582,1194–1196,1211–1219 uses objects missing required pointer fields or a record schema. Forcing N:211 to return false in memory left all 39 tests green. An otherwise valid pointer and a v1 release line with 128 nested arrays in a note (depth 129 including the object) then passed, including release of B. Both refused on the delivered module (N:275–276,329–332,445–446). Use those valid shapes at 128 and 129 and assert the depth reasons. The runner's A03 lowers the limit to 100, testing the other direction (`docs/drafts/m1_item5_p1_20261223/run_broken_rules.py:537–540`, T:600–603).

### Q6

No other LIVE objection. The following qualifications belong with the limits.

- **N:175–182** omits `RecursionError` from the path conversion catch. T:253–261 with `exc=RecursionError("ZZFILEMARKZZ")` propagated that text for pointer, dataset and root. R/attack1/ATTACK_s692a.md:96 records unlisted exceptions generally. This one is expressly listed in B:165. Include it in the existing catch. The caller's pre-existing exception context remains a separate limit (B:164).
- **Limit 3.** N:14–16 overstates rename detection. Replacing a plain file immediately before the actual open admitted the new old-key bytes. N:244–256 compares the open descriptor with the path after opening. It does not pin an earlier inode. Keep the two-swap caveat (R/read/limit3_swap.txt:2–6).
- **Limits 5, 6 and 8.** T:328–340 also checks explicit imports from the module. Keep “at least” for the missing tests. A34 removes the `RecursionError` catch despite its OSError caption (R/fix2/mutate_s700a.py:40). Include `pending_root` in limit 8 and qualify the phase list by the exact v1 schema (N:414–419,463–474). Another game's old-key example assumes an ordinary unrecorded file with valid keys.
- **Scope of opening and validation.** N:581,608,646–647 skips candidate lookup for a reader. A candidate pointer explicitly supplied as data was opened and refused. A current pointer supplied as data was opened twice and refused (T:885–892). Limit “once” to valid dataset inputs. Candidate identity checks path and digest only (N:526–536). The earlier limitations on candidate shape and a dangling record parent remain recorded at R/attack1/ATTACK_s692a.md:93–94.

## Verification

All 28 request hashes matched. All five `SHA256SUMS` checks and the reverse patch check passed. I activated `~/venvs/torch` and used a source-only `git archive HEAD` scratch tree under `/tmp` plus N and T. Pytest and script each passed 39 guard tests. The two label suites passed 26 with 3 expected failures. My first reduced archive omitted `preflight_check.py` required by `scripts/gate12_parity_gate.py:128`. Adding that base source resolved the import failure. Combined rerun gave 65 passed, 3 expected failures.

Local `strace` was **UNAVAILABLE** because ptrace was denied. Linux inotify observed zero opens in both test modes on seven planted files (two pointers, two versions, alias, record, staged file) and all seven control opens. This complements R/read/open_audit.txt:94–97. I ran the focused synthetic probes and in-memory controls above. I read the runner and the supplied mutation, random comparison and swap reports. I did not repeat the 92-run campaign or the 200,000-object comparison. No pipeline, worker or real data was used.
