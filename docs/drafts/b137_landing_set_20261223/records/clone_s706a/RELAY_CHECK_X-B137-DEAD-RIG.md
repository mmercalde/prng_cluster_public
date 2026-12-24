# RELAY_CHECK X-B137-DEAD-RIG R2 (s706a, 2026-12-23)

Request checked: `~/s706a_inputs/b137/req/X-B137-DEAD-RIG_R2_ALPHA_REVIEW_REQUEST.md`, 300 lines, sha256
`77cdb1a86c65ce8916468021ebf5eebd4d591fe83cd44e5aad03543186a2e407`. Main: `665e8b4d3be0a844cdf8df8539c74acdbad36d39`. Nothing here measures hit rate.

## Prior record

**Searches run** at `665e8b4`, in this worktree, the request's own searches with its scopes:
- `grep -rlE 'B137|dead.rig|rescore.margin|X-B137' docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/BACKLOG.md docs/LEADS.md docs/TODO_CONSOLIDATED.md`: one file, the to-do list (as on `b6f5e60`).
- `ls docs/exchange/to_beta docs/exchange/from_beta | grep -i b137`: two files, the R1 request and review; no R2 reply.
- `grep -n -E '^\| *B137 ' docs/TODO_CONSOLIDATED.md`: one row, now `:409` (was `:407`).
- `grep -rn 'B208' docs/`: **four lines** (was two): the to-do header `:7`, `docs/drafts/nw_landing_set_20261223/todo_edit.diff:10`, and B156's
  `docs/drafts/b156_landing_set_20261223/todo_edit.diff:7` and `:10`. All four read "B202 to B204 and B208 are not on this list"; no row B208 exists.
- `grep -rliE 'zero byte|NUL byte' docs/`: 11 files (as on `b6f5e60`). `grep -rlE 'B145|P-Q3'` over the first scope and `docs/exchange/`: the same two files.
- Also: `git diff --name-only d1ec02e b6f5e60` (only `docs/exchange/`), `git diff --name-only b6f5e60 665e8b4`, and `sed -n` of the to-do lines the request cites, on both commits.

**Documents that decide or record this:** `docs/exchange/RELAY_PROTOCOL.md` §2 (name, layout), §3, §5; `AGENTS.md` §5 ("Each states its review class, the base
commit, the files under review, and numbered questions"); `scripts/beta_relay.py:71`, `:483-498`; the R1 request
(`docs/exchange/to_beta/X-B137-DEAD-RIG_R1_ALPHA_REVIEW_REQUEST_dead_rig_rescore.md:9` its class line, `:60` its clone line); s701a's report, points 1 to 3.

| Item | Label |
|---|---|
| To-do line numbers moved with B156 (seven places, and the searches block) | NEW |
| B208 now found four times; still free | NEW (count); the number being free is ALREADY RECORDED (request :9-10) |
| "Main is now `b6f5e60`" and what changed since the base | NEW (main moved) |
| The request names no review clone; the folder it sends Beta to is not on main | ALREADY RECORDED (s701a point 2); the clone sentence is NEW |
| No review-class line; no allowed-answers line | NEW (R1 had the class at `:9`) |
| s701a point 1 (the zero-byte qualifier) | ALREADY RECORDED; it is in the request (lines 247-250, limit 4) |
| s701a point 3 (the B145 brief folder not on main) | ALREADY RECORDED; the request does not point to it, so no clone file is needed |
| CHANGES A RULING | none |

**Not searched:** `logs/e2e_session/`, the host, SER8, the Kamrui, the private repository, the rigs.

## What the relay checks, and the request against it

`beta_relay.py` checks the request only by path and name, then that the reply does not exist (`run_relay`, `:483-498`). It reads no section of the request.

| Check | Rule | This request |
|---|---|---|
| Folder | directly inside `docs/exchange/to_beta/`, not a symlink | the lead copies it there; pass then |
| Name | `^X-<id>_R<n>_ALPHA_.+\.md$` (`:71`) | `X-B137-DEAD-RIG_R2_ALPHA_REVIEW_REQUEST.md` matches; thread `X-B137-DEAD-RIG`, round 2 |
| Reply absent | `docs/exchange/from_beta/X-B137-DEAD-RIG_R2_BETA_REVIEW.md` | absent on `665e8b4` |

Protocol and `AGENTS.md` §5, by reading:

| Rule | This request |
|---|---|
| Name with a topic (§2.2) | No topic part. **Use `X-B137-DEAD-RIG_R2_ALPHA_REVIEW_REQUEST_dead_rig_rescore.md`**, R1's topic. Not `_DRAFT_r4c` (s672a's unsent draft) |
| Review class | **missing.** R1 stated it (`:9`, "Before commit: coordinator code ... and the launch path"). Edit P2 |
| Base commit | yes, line 68: `d1ec02e`, with main named |
| Files under review | the package by sha256 (line 70) and its folder (line 68); **no review clone named.** Edit P1 |
| Numbered questions | partly: Q1, Q3, Q6 (i)(ii), Q6-iii, Q9, Q7 and question 0 carry labels; "F5", "The hash rule", "The ruled rule against rule C, and the zero byte" and "Step 2" are bold headings without a number. The relay reads only Beta's table; Beta will name the rows. Not edited |
| Allowed answers | **missing** (the FT request has them at its line 222). Edit P3 |
| `## Prior record` first | yes, line 3, right after the title, searches directly under it |
| At most three rounds | round 2 of this thread; the owner approved rounds 3 and 4 of the fix (request :22, :26) |
| No other writer during the run | the clone is outside main; build it, and see `CLONE OK`, before the relay starts |

## Sentences untrue or out of date on `665e8b4`

B156 added two header lines and three rows to `docs/TODO_CONSOLIDATED.md`. Every line the request cites moved: `:5`→`:7`, `:21`→`:23`, `:204`→`:206`,
`:206`→`:208`, `:407`→`:409`, `:415`→`:417` (each read on both commits: same row). The package touches none of the files that changed after `d1ec02e`; it
applies to `665e8b4` cleanly and gives the five sums of `logs/code_under_test.sha256` (checked in `git archive` trees of `d1ec02e` and of `665e8b4`).

| # | Old | New | Why |
|---|---|---|---|
| S1 | every search below run again on `b6f5e60` for this request, and the counts are from that run): | every search below run again on `b6f5e60` for this request and again on `665e8b4`, main now, by s706a; the counts and line numbers are from the run on `665e8b4`): | so S2 to S5 can hold on main |
| S2 | one row, `:407`. | one row, `:409`. | moved |
| S3 | `grep -rn 'B208' docs/`: two lines, the to-do header `:5` and a copy of it (`docs/drafts/nw_landing_set_20261223/todo_edit.diff:10`); both say that B208 is not on the list, so the number is free. | `grep -rn 'B208' docs/`: four lines, the to-do header `:7` and three copies of it (`docs/drafts/nw_landing_set_20261223/todo_edit.diff:10`, `docs/drafts/b156_landing_set_20261223/todo_edit.diff:7` and `:10`); all four say that B208 is not on the list, so the number is free. | count changed |
| S4 | The to-do header `:21` (B195 to B199 reserved). | The to-do header `:23` (B195 to B199 reserved). | moved |
| S5 | two files, the to-do list (row `:415`) | two files, the to-do list (row `:417`) | moved |
| L1 | Row B137 `docs/TODO_CONSOLIDATED.md:407` | Row B137 `docs/TODO_CONSOLIDATED.md:409` | **untrue on main** |
| L2 | Row B145 `docs/TODO_CONSOLIDATED.md:415` | Row B145 `docs/TODO_CONSOLIDATED.md:417` | **untrue on main** |
| L3 | The Q5 merge-read weakness: `docs/TODO_CONSOLIDATED.md:204` | The Q5 merge-read weakness: `docs/TODO_CONSOLIDATED.md:206` | **untrue on main** |
| L4 | Q5 ALREADY RECORDED (`:204`) | Q5 ALREADY RECORDED (`:206`) | **untrue on main** |
| L5 | (row B145, `docs/TODO_CONSOLIDATED.md:415`, | (row B145, `docs/TODO_CONSOLIDATED.md:417`, | **untrue on main** |
| L6 | retire or lock the old producers under `docs/TODO_CONSOLIDATED.md:206`. | retire or lock the old producers under `docs/TODO_CONSOLIDATED.md:208`. | **untrue on main** (`:206` is now the multiset row) |
| L7 | Q5 (`docs/TODO_CONSOLIDATED.md:204`) | Q5 (`docs/TODO_CONSOLIDATED.md:206`) | **untrue on main** |
| M1 | Main is now `b6f5e60f32ebf1e0a4fb5e0bbe83dd460153a2a5`; only files in `docs/exchange/` changed between the two, and the package applies to it cleanly. | Main is now `665e8b4d3be0a844cdf8df8539c74acdbad36d39`. Between the two, the commits up to `b6f5e60` changed only files in `docs/exchange/`; the two after it changed `docs/TFM_DECLARED_TEST.md`, `docs/TODO_CONSOLIDATED.md` (rows added, so its line numbers in this request are those on `665e8b4`), one folder under `docs/drafts/`, and B156's `scripts/proof_lane.py`, its policy file and five test files. None of them is a file of the package, and the package applies to `665e8b4` cleanly. | **untrue on main** |
| P1 | The package, its last part and `READY_b137_r4c.md` are in `docs/drafts/b137_r4c_20261223/`. | The package, its last part and `READY_b137_r4c.md` are in `docs/drafts/b137_r4c_20261223/` in the review clone `~/tfm_worktrees/b137-beta-r2-20261223` on VM101: HEAD `d1ec02ecf90452ad57f00c345e705af469f375f8`, no remote; the package is applied and not committed. That folder is not on main. Its `logs/` folder is git-ignored and is there as plain files. | no clone named; the folder is not on main (s701a point 2) |
| P2 | Base: built on `d1ec02ecf90452ad57f00c345e705af469f375f8`. | **Class.** Before commit: coordinator code (`scripts_coordinator.py`) and the launch path of runs that count (`run_step3_full_scoring.sh`, and now Step 2's `run_scorer_meta_optimizer.sh`), as in R1. (new line) Base: built on `d1ec02ecf90452ad57f00c345e705af469f375f8`. | review class missing |
| P3 | `## Questions` | `## Questions`, then a blank line and: Allowed answers: `NO OBJECTION` · `OBJECTION` (with `LIVE` or `THEORETICAL`) · `SUGGESTION` · `NEEDS EVIDENCE`. | allowed answers missing |

`fix_request_X-B137-DEAD-RIG.py` applies all 16 to a copy and prints the diff (`fix_request_X-B137-DEAD-RIG.out`). S1 and S3 join two request lines into one;
the words are as above. The class wording in P2 is mine, built from R1's `:9`; the lead or the advisor may word it otherwise.

## The review clone and its files

The request names three files in its folder: `package_b137_r4c.diff` (with its sha256), `r4c_only.diff` and `READY_b137_r4c.md`. All three are in
`~/tfm_inbox/kr/s672a/docs/drafts/b137_r4c_20261223/` with the right sha256 (the package's is the request's; the other two equal the lead's inputs and s672a's
`SHA256SUMS`). That folder is the lead's `b137/r4c/` input file for file. The earlier papers the request says are not in the folder are not copied.
`mk_b137_beta_r2.sh --dry-tree` printed 8 `ok` lines (the three, the five code and test sums, the 1650 and 639 line counts) and `CLONE OK`; with
`DROP_DRAFT=1` the same.

Base: the script uses `d1ec02e`, the commit the request names as the base the package was built on (R1's clone was then-current main; B161's was
detached at its base). If the lead prefers main, set `BASE` to `665e8b4…` and change P1's HEAD; the package applies there too.

Files git ignores: the folder's `logs/` (54 files, `.gitignore:93`). Copied as plain files, as the R2 transport clone held its two ignored logs. The B137 R1 clone
had none.
