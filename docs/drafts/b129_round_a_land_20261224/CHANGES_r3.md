# CHANGES_r3: the round A request, READY and clone script refitted to B35 on main (s741a, 2026-12-24)

Old: s736a's files (`~/s741a_inputs/req/`, sums in `req/SHA256SUMS`). New: the files of this folder. Reason for every change: B35 r3 landed as `b7c5e93`, so the base is `b7c5e93`, B35 is no longer applied by the clone, and the sentences that said it was not landed were no longer true. Each of the 11 files B35 r3 changes has on `b7c5e93` the bytes B35 r3 gives, and the six remaining diffs apply on `b7c5e93` in order, so no sha256 of a finished file changed. Nothing else was reworded. `diff` of old against new shows only the places below.

## The request (`X-B129-ROUND-A_R1_ALPHA_REVIEW_REQUEST_loopback_round_a.md`)

| # | Where | Old | New |
|---|---|---|---|
| 1 | line 3 | "Drafted by s736a, 2026-12-24. Nothing in this request ..." | "Drafted by s736a, 2026-12-24; refitted by s741a, 2026-12-24, to the base `b7c5e93`, where B35 is landed. Nothing in this request ..." |
| 2 | "Read this first" | "The two packages stand on B35 r3 and on B119, and **neither of those is landed**: the clone applies them first." | "The two packages stand on B35 r3 and on B119. **B35 r3 is landed** (`b7c5e93`, the base); **B119 is not landed**: the clone applies it first." |
| 3 | Prior record, "Searches run" | "(s736a, at `53e23ae`)." | "(s736a, at `53e23ae`; run again by s741a at `b7c5e93`, with the same counts and files)." |
| 4 | "What already records the subject" | "`docs/TODO_CONSOLIDATED.md:409`, row B129" | "`docs/TODO_CONSOLIDATED.md:411`, row B129" (B35's landing added two lines above it) |
| 5 | "Not searched" | "`READY_s719a.md` (the build of item 7) was not in my inputs, nor in the repository; see limit L14." | "`READY_s719a.md` (the build of item 7) is not in the repository; it is among the records (`R/s719a/READY_s719a.md`), for limit L14." |
| 6 | "Base commit" | "`53e23ae6ef0d7b1228d9c65637e6bc8055102b7e`." | "`b7c5e937406c26d4aa9eed63fa8958b56e7a4204`. It holds B35 r3." |
| 7 | "Where to read" | "and seven diffs are applied and not committed: B35 r3, B119's four, A-W and A-G." | "and six diffs are applied and not committed: B119's four, A-W and A-G. B35 r3 is in the base." |
| 8 | "What lands", first row | "B35 r3, then B119 (`package_b119_land.diff`, ...) \| their own landings, before round A \| their own records; not part of this review" | "B119 (`package_b119_land.diff`, ...); B35 r3 is landed, `b7c5e93` \| its own landing, before round A \| its own record; not part of this review" |
| 9 | heading | "The files in the clone after the seven diffs" | "The files in the clone after the six diffs" (the 11 rows of that table are unchanged) |
| 10 | "The records" table | row `R/r2/READY_round_a_r2.md` \| 148 \| `5265d14c...a49a4` | row `R/r3/READY_round_a_r3.md` \| 149 \| `71e84ec3...f1e4`, then a new row `R/r3/CHANGES_r3.md` (this file; its sha256 is in the request and the script). The row `R/r2/CHANGES_r2.md` stays, same bytes |
| 11 | "The records" table, last row | (nothing) | new row `R/s719a/READY_s719a.md` \| 126 \| `9b35fe88...e1aee` (from `~/s741a_inputs/s719a/`) |
| 12 | sentence under that table | "`R/r2/READY_round_a_r2.md` is s727a's READY with s731a's findings added; `R/r2/CHANGES_r2.md` lists each change, old and new." | "`R/r3/READY_round_a_r3.md` is s727a's READY with s731a's findings added (r2, `R/r2/CHANGES_r2.md`) and refitted to this base (r3, `R/r3/CHANGES_r3.md`); each CHANGES file lists its changes, old and new." |
| 13 | "The proof" | "(base `56515f3` for s727a, `a682fa7` for s731a; no file of the seven diffs changed on main since, and all seven apply on `53e23ae`, checked by s736a with `git apply --check` in order)" | "(base `56515f3` for s727a, `a682fa7` for s731a; on main since, only B35's landing `b7c5e93` changed files of these diffs, and each of the 11 files B35 r3 changes has on `b7c5e93` the bytes B35 r3 gives; the six diffs apply on `b7c5e93` in order, checked by s741a with `git apply --check`)" |
| 14 | limit L14 | "**L14.** Named in `READY_s727a.md` ("L12 to L14 of the earlier READYs stand"). Its wording is in `READY_s719a.md`, which is not among these records." | "**L14** (s719a, `R/s719a/READY_s719a.md`). "A take-over that cannot get the lock within 10 s is refused."" (`READY_s719a.md:122`, word for word) |

Not changed, on purpose: Q1 to Q4 (Q4 stays), every line number of `agents/watcher_agent.py` and `gate12_launch.sh` (the finished files have the same bytes), `watcher_policies.json:203` (same line on `b7c5e93`), the Beta review lines `:52`, `:63`, `:71`, `:73` and `ATTACK6_s220a.md:36-74` (files unchanged since `53e23ae`), the 11 rows of the finished files, and every other record row.

## The READY (`READY_round_a_r2.md` to `READY_round_a_r3.md`)

| # | Where | Old | New |
|---|---|---|---|
| 1 | Prior record table, after the r2 row | (nothing) | "\| r3: the base moved to `b7c5e93`, where B35 r3 is landed \| NEW (documents only; s741a) \|" |
| 2 | Title | "... (r2: s731a's findings added by s736a, 2026-12-24)" | "... (r2: s731a's findings added by s736a, 2026-12-24; r3: refitted to B35 on main by s741a, 2026-12-24)" |
| 3 | `Base:` line | "Base: 56515f30759a9bc398cfed7923cc916233be817c, then B35 r3, then B119 (...). base 56515f3, main 56515f3 (the worktree's HEAD; main itself was not read)." | "Base: b7c5e937406c26d4aa9eed63fa8958b56e7a4204 (r3, s741a), which holds B35 r3, then B119 (...). base b7c5e93, main b7c5e93 (the worktree's HEAD; main itself was not read). s727a built on 56515f30759a9bc398cfed7923cc916233be817c, then B35 r3, then B119; each of the 11 files B35 r3 changes has on `b7c5e93` the bytes B35 r3 gives, and the six diffs apply on `b7c5e93` in order (s741a)." |
| 4 | "Main moved, no overlap" | "... Every diff applied without a refit." | "... Every diff applied without a refit. (s727a, at `56515f3`; for `b7c5e93` see the Base line.)" |

Not changed: the to-do row text (it still names `round_a_request_s736a/READY_round_a_r2.md`; where r3 lands is the lead's), every test result, limit and line number.

## The clone script (`mk_round_a_beta_r1.sh`)

| # | Where | Old | New |
|---|---|---|---|
| 1 | header, INPUTS | "fix1/, attack2/, attack1/ and prev/ (the layout of ~/s736a_inputs)" | "fix1/, attack2/, attack1/, prev/ and s719a/ (the layout of ~/s741a_inputs)" |
| 2 | header, files beside it | "The request, READY_round_a_r2.md and CHANGES_r2.md" | "The request, READY_round_a_r3.md, CHANGES_r3.md and CHANGES_r2.md" |
| 3 | header, order | "Order (...): B35 r3; B119's four diffs; A-W; A-G" | "BASE holds B35 r3 (landed as b7c5e93), so it is not applied (s741a). Order (...): B119's four diffs; A-W; A-G" |
| 4 | `src()` | `r2/*` from beside the script | `r2/*` and `r3/*` from beside the script |
| 5 | `DIFFS` | first line `prev/b35/package_b35_land.diff` | removed: six diffs. The B35 diff stays in `TABLE` as a record the request names; it is copied, not applied |
| 6 | `TABLE` | `5265d14c...a49a4 148 r2/READY_round_a_r2.md` | `71e84ec3...f1e4 149 r3/READY_round_a_r3.md` and a new row for `r3/CHANGES_r3.md` |
| 7 | `TABLE`, last row | (nothing) | `9b35fe88...e1aee 126 s719a/READY_s719a.md` |
| 8 | NOTE loop | `for s in fix1 attack2 attack1 prev` | `for s in fix1 attack2 attack1 prev s719a` |
| 9 | two texts | "the seven diffs" (step 3 comment; the `git status` miss text) | "the six diffs" |

`PACKAGE` (the 11 finished files, sha256 and lines): no row changed. Old and new are equal: the base changed none of them (checked by s741a on a `git archive` tree of `b7c5e93` with the six diffs applied). The `git check-ignore --no-index --stdin -v -n` line was tried in a scratch repository with the repository's `.gitignore` and all 295 record paths: its `::<TAB>path` lines equal the untracked paths `git status` shows (161 of 161), so it was not changed.
