# X-M1-ITEM4 R1: Alpha review request. CODE review before commit: the scraper is joined to its fetch transport, a page that forwards to another listed page is refused, and a one-time script masks the saved pages (M1 item 4, rows B230, B78); off until the owner fills in his settings

## Prior record

**Searches run** (s829a, 2026-12-24, in a worktree at `376c101`). `/bin/grep -rlE -- "<term>" S | sort -u`, S = `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange` (`TB_RULING_*` includes the requests). Counts are files.

| Term | Files | Opened for this request |
|---|---|---|
| `M1-ITEM4\|ITEM4_R\|M1 item 4` | 11 | none holds a request or review of M1 item 4; the hits are other items' requests and reviews, the two ledgers and the to-do list (file names read, the to-do rows below read) |
| `scraper_transport_adapter\|mask_saved\|REDIRECTED_TO_OTHER_PAGE` | 0 | |
| `FETCH-TRANSPORT` | 10 | Beta's R1, R2, R3 at their answer tables (R1:7, :37-45; R2:38-46; R3:47-54); `DEFERRED.md:65`, `:71-72`; `LEDGER.md:176-186` |
| `U4-SCRAPER` | 5 | Beta's R1 at `:1-5`, `:36-39` |
| `X-M1-ITEM6\|X-ITEM6` | 26 | `X-M1-ITEM6_R1_BETA_REVIEW.md:1-6`, `:42-51`; `DEFERRED.md:80`. `X-ITEM6_R1` and `X-ITEM6-PLAN_*` are the older item 6 of Steps 0 and 1, not M1 item 6 (read at `X-ITEM6_R1:18-24` only) |
| `robots\.txt` | 1 | `X-6P2-SCRAPER_R2_ALPHA_REVIEW_REQUEST_rev7.md:163` (a question list only) |
| `user_agent` | 0 | |
| `unreleased draw\|draw is unreleased\|unreleased` | 14 | `X-6P2-SCRAPER_R1_BETA_REVIEW.md:60` (file names of the rest only) |
| `CONTAINS_UNSEEN` | 5 | `X-6P2-SCRAPER_R3_BETA_REVIEW.md:12` |
| `G-POLITE` | 5 | file names only; the transport's head text (`utils/scraper_fetch_transport.py:1-8`, rules 8 and 9 at `:51-67`) was read in their place |
| `outcome_known\.jsonl` | 4 | file names only |
| `masked (cop\|page)\|mask the saved\|saved pages` | 0 | |

Also: `/bin/grep -nE "^\| *(B78\|B139\|B209\|B226\|B230\|C22\|C25) " docs/TODO_CONSOLIDATED.md`, each row read in its opening part. No file name under `docs/exchange/` holds `X-M1-ITEM4_`: this is a new thread. The older `X-ITEM4C_*` and `X-ITEM4-STEP2_*` threads are a different item 4 (Step 2 reach, November) and were not opened.

**What already records the subject.** Rows are named; their line numbers move with every landing that edits the to-do list (line at `376c101` in brackets).

| Where | What |
|---|---|
| `docs/TODO_CONSOLIDATED.md` row B230 (`:558`) | U4, the run program `daily3_scraper.py`, DONE `4128f4f`, "built in part": a dry run fetches nothing, `--stage` is refused; "the fetch transport is on main but U4 is not wired to it"; 30 stated limits; Beta X-U4-SCRAPER R1 Q1 LIVE, fixed in s739a, "Beta has not seen the fix" |
| row B78 (`:409`) | the dataset ends 2026-02-26; the scraper cannot fetch or stage anything real; page addresses, layouts and limits are owner points still open |
| row C25 (`:593`) | the scraper track; the transport `utils/scraper_fetch_transport.py` is on main |
| row B209 (`:540`) | the owner-notice writer (`utils/owner_notice.py`), which the scraper's notices go through |
| row B226 (`:555`) | M1 item 6, first part, DONE `36c0a3b`: the read-only status of the real dataset; real `--stage` and `--release` stay refused |
| row B139 (`:470`) | the state backup: "Nothing holding an unreleased draw value leaves VM101" (owner 2026-12-11 09:00); a staged file's name counts as holding one (09:17) |
| row C22 (`:590`) | the non-git scratch records; the four November fetch logs are named in `docs/drafts/scratch_records_v1/MANIFEST.txt:965`, `:3953`, `:4016`, `:4017` (names, sizes and sums only) |
| `X-FETCH-TRANSPORT_R1_BETA_REVIEW.md:7` | the owner's approval of 2026-12-22 9:35 AM (RF:4271-4278, cited there, not opened here): exact configured targets, counted redirects, missing versus unreadable robots, a disallowed site closed for the run, the retry waits |
| `X-U4-SCRAPER_R1_BETA_REVIEW.md:5` | the owner's source rules of 2026-12-21 11:49 AM (RF:3897-3911, cited there, not opened here); rule 1: a stored draw is compared with no site |
| `utils/scraper_fetch_transport.py:51-56` | rule 8: "The one-time read of each listed site's robots file is a real fetch, so it needs the owner's yes at that time; the dry run is where it is asked" |
| `utils/scraper_config.py:24-32` (with the package) | owner 2026-12-10 10:57 (one request at a time per host, a 5-second gap, at most 2 retries); owner 2026-12-22 9:25 and 11:15 (the four waits) |

**Labels.**

| Item | Label |
|---|---|
| The scraper fetches the real pages politely and decides on the draws, so that TFM learns from live draws by itself | ALREADY RECORDED as the requirement (M1 item 4; rows B230, B78) |
| The connection of U4 to the transport (`utils/scraper_transport_adapter.py`, `main()`, `go()`) | ALREADY RECORDED as the gap (row B230); the code is NEW to you |
| The five new settings and their ruled values | ALREADY RECORDED (owner 2026-12-22, as cited at `utils/scraper_config.py:28-32`) |
| A page that forwards to another listed page is refused (`REDIRECTED_TO_OTHER_PAGE`) | NEW (attack l150a B1; READY_l133a, "For the lead to decide first", 1). It narrows nothing the transport's rule 9 allows: the transport still follows the forward, the adapter does not file the page under the first name. Q1 asks whether this is a new rule |
| The masking script (`scripts/scraper_mask_saved_pages.py`) | NEW code; the masking rule is ALREADY RECORDED (READ_PLAN "What is kept", cited by READY_l133a; not among s829a's inputs) |
| Each missing and unknown setting named | NEW (attack l150a G2) |
| B1, B2, G1 to G7, N1 to N6 of the attack l150a | ALREADY RECORDED (`att/ATTACK_l150a.md:27-99`) |
| The two landing orders beside item 6 | ALREADY RECORDED (READY_l152a:47-56) |
| Beta's X-U4-SCRAPER R1 Q1 fix, which Beta has not seen | ALREADY RECORDED (row B230); not in this package, not asked |
| Beta's deferred THEORETICAL items of the transport | ALREADY RECORDED (`DEFERRED.md:65`, `:71-72`); this package changes no transport line |
| Anything that changes a ruling | none |

**Not searched:** the owner's ruling files under `logs/` (cited only through the reviews and files named above), the hosts, VM101 outside the worktree, SER8 archives, the private repository, project files not in the repository, `docs/drafts/` as a whole, `~/bin/tfm_state_backup.sh`, the briefs of l133a, l150a and l152a and the READ_PLAN, item 6's package `package_i6_land.diff` (not among s829a's inputs), and every saved page, fetch log, dataset, pointer and draw file (not opened, not looked for).

## Request

- **Review class: BEFORE COMMIT.** The package is the launch path of the first contact of TFM with the real sites: `daily3_scraper.py` `main()` builds the real transport, and the settings decide what it asks.
- **Base commit:** `ee19d3888f84f1a6612525ec9f5d80366f5a7302`. Every "the base" below means this commit.
- **Built on `1b618e0`** by l152a (READY_l152a:5), after the attack l150a on the first round l133a (built on `7569cf9`, READY_l133a:5). None of the nine files differs between `1b618e0` and `376c101` (the clone script checks every one by sha256 on your base). **Two forms of the package, one content:** `pkg/package_l152a.diff` when item 6's real stage is not on the base, `pkg/package_l152a_on_i6.diff` when it is. They differ in `daily3_scraper.py` (the head text and the first lines of `main()`), `tests/test_scraper_u4.py` and `tests/scraper_u4_mutants.py` (their fit to item 6's lines), and `tests/test_scraper_transport_adapter.py` (one more test, `TestCommandWithBoth`, 423 lines against 401). READY_l152a:56: "Do not land `package_i6_land.diff` and `package_l152a.diff` together as they are." The clone script takes the one that fits and prints which.
- **Review clone:** `/home/michael/tfm_inbox/vm/lead_20261224/beta_copies/i4-beta-r1-20261224` on VM101, made by `mk_i4_beta_r1.sh --base <the base>` (`git clone --shared`). HEAD is the base, no remote, the package applied and not committed: `git status` shows five changed files and four new ones.
- **Records in that clone:** `docs/drafts/m1_item4_beta_r1_20261224/`, with `pkg/` (both packages, the delta since l133a, the masking part alone, READY_l152a, the owner's page) and `att/` (the attack l150a and the first READY l133a). Every record path below starts there.
- **Boundary:** write nothing except your review file. Run anything under a temporary directory. Synthetic data only; no dataset, draw, pool, saved page or fetch log of the project. **No contact with any site and no socket:** the tests trap the real sender and every socket call (READY_l133a, A5); keep it so. Do not fill in `configs/scraper_6p2.json`.
- **Who did what:** built by Claude agents l133a and l152a. Attacked by l150a on l133a, which wrote none of it. l152a has had no attack of its own; its fixes follow l150a's text. This request is by s829a, which ran no test and no program of the repository; it tried the clone script in a `git archive` tree of `376c101` (CLONE OK, the first form).

Nothing here measures hit rate. It joins two landed parts so that one command can fetch the pages the owner lists and decide on the draws.

## What it is

The scraper's run program `daily3_scraper.py` (U4, landed) and the polite fetch transport `utils/scraper_fetch_transport.py` (landed) speak different forms, so on main no dry run fetches anything. The new `utils/scraper_transport_adapter.py` (79 lines) turns the scraper's settings into the transport's, opens one run that checks every setting and sends nothing, gives back each page or a coded failure, and keeps one log row for each request sent; it adds no wait, retry or cap of its own. Its one refusal: a page that answered from another address than the one asked for is not read under the first name (`REDIRECTED_TO_OTHER_PAGE`), because two sites forwarding midday to evening put two wrong midday draws in the stage in the attack's case E. Five settings are new (four ruled waits and the text a site sees, `user_agent`, committed as null), each missing or unknown setting is named, and while any setting is null the plain command prints `PLAN_ONLY` and sends nothing. A separate one-time script masks every digit and number word in the saved November pages so that the page readers can be redone on them without anyone seeing a draw.

Line places are in the tree of the base with `pkg/package_l152a.diff`.

- **The hand-over.** `main()` builds `Env(transport=TransportAdapter())` when it is given no `env` (`daily3_scraper.py:744-747`). `go()` opens the run before the intake (`:560-561`), so a refused setting leaves no intent line and no file; `read_keys` uses that run (`:445`).
- **The adapter.** `fetch_settings` (`utils/scraper_transport_adapter.py:23-39`); `_Run.fetch` (`:48-60`), the refusal at `:55-57`; the time of a failure is that of the request that failed, or now when none was sent (`:58-60`); `records()` holds host, path, status, time and bytes only (`:62-64`); a refused setting is `CONFIG_REFUSED: transport.<CODE>` with no chain (`:73-79`).
- **The settings.** `utils/scraper_config.py`: `RULED_WAITS` (`:31-32`, start and ceiling 5 to 60, Retry-After 1 to 120, crawl delay 1 to 60); `_names` (`:109-115`) names `missing:` and `unknown:` keys, an odd key as `?`; `user_agent` null is "not set", empty or not text is refused (`:211-216`). `configs/scraper_6p2.json`: the five keys, `user_agent` null, and `stage_image_look_seconds` 900 (the advisor's value, needed only for `--stage`).
- **The masking script.** `scripts/scraper_mask_saved_pages.py` (224 lines, standard library only): every digit of any script and its escaped forms to `0`, number words to `zero`, packed text after its mark to `base00,0`; a file is `NOT WRITTEN` when the word base64 or `atob` stands without a place, a long run of packed letters is left, or a second look finds a number (head text `:1-15`). It prints name, sizes and the word, never a line of content (`:192`). `--addresses` prints the address column of a fetch log (`:197-205`).
- **Tests.** New `tests/test_scraper_transport_adapter.py` (401 lines; 423 in the second form) and `tests/test_scraper_mask_saved_pages.py` (337); in `tests/test_scraper_u4.py` the settings tests and the redirect cases; four entries in `tests/scraper_u4_mutants.py`.

**What is off, and what the owner fills in.** With the committed settings nothing is fetched: hosts, pages, `user_agent` and five limits are null, the plain command prints `PLAN_ONLY`, `--stage` stops at `SETTINGS_NOT_SET` and, with full settings, at `STAGER_NOT_LANDED` while item 6's stage is not on main. The owner fills in `configs/scraper_6p2.json` (`pkg/DRY_RUN_PAGE.md` section 1): the four sites and their pages, **the final address only**; `run_request_cap` and `host_request_cap` (27 and 9 cover five pages on four sites at worst); `timeout_seconds`, `request_deadline_seconds`, `max_page_bytes` (20, 60 and 5000000 are this builder's suggestions, not rulings); and `user_agent` last, because once it is filled in **the same command goes out at once**. He also gives his yes for the one-time `robots.txt` read of each site and for the run. Before the first dry run teaches anything, the four page readers are redone against the masked pages; with today's made-up readers every real page ends as `KEYS_NOT_PARSED` (DRY_RUN_PAGE.md:5-6).

## Files

Hashes and line counts on the base, before and after `git apply` (s829a, in a `git archive` tree of `376c101`; the clone script checks each again on your base).

**First form, item 6 not on the base: `pkg/package_l152a.diff`.**

| File | +/- | Lines before | Lines after | sha256 before | sha256 after |
|---|---|---|---|---|---|
| `configs/scraper_6p2.json` | 6/1 | 28 | 33 | `35395bf7cccd4bb7ac9b71f95ff3b37168a5cccd946d21113c3652e18c3a2e0f` | `c05409feea88767253ded8e99aa5c38dc07f322f7da80575f6b96fda7ffd352d` |
| `daily3_scraper.py` | 8/4 | 768 | 772 | `c85721ce4a08fa8f0a06b7b1feaeba6de76d09cf32a2b9d92f4032a8f4005692` | `affa684378d888617cb7f7b360e18f0534389b8ab67d3656bb68eb9e0ab6a8fe` |
| `tests/scraper_u4_mutants.py` | 21/3 | 633 | 651 | `be3a9b55c99f54661e2d211f9fd13bdeb69384f705bf3796f424c6b4e56b2d8f` | `c7db010d52e0e3f0fb0a38d3baccee4b1992779caca9c6e223c44f40d0fc3c9d` |
| `tests/test_scraper_u4.py` | 54/4 | 2344 | 2394 | `7fb8ca6dcf5739e35afbd3bd073eafae1abff431448a03f71d81fb76484aec97` | `8c6d5ad30e9e853c108f1743c4b36cb592b71b16a9021bbf6fdbd16ac0b14bd7` |
| `utils/scraper_config.py` | 48/16 | 225 | 257 | `f500676f67dd17fae38f3fadee6c5bda362706848848355892109839f601d9a0` | `6e89aa3b1782b86fd6e7c9ea9a47b7f516affc31d463226a0d2c8881c4bb3505` |
| `utils/scraper_transport_adapter.py` | 79/0 | new | 79 | new | `8f5b245157198e5f2e57320d65578d114de0a2fff754886fcc79614a16c851ac` |
| `tests/test_scraper_transport_adapter.py` | 401/0 | new | 401 | new | `89938b7b26282985a9d318e47745072aaf733caefcc4be6a59eb42a334d9ee13` |
| `scripts/scraper_mask_saved_pages.py` | 224/0 | new | 224 | new | `340d92866d0a8d46872e2e5eee5f0bfb3266b49d0b2621d52c47f540d3f7a1d1` |
| `tests/test_scraper_mask_saved_pages.py` | 337/0 | new | 337 | new | `f949016ee52241b1293b68f317cf63945b6f5a024a5dd17ae0c8cb2137160746` |

**Second form, item 6 on the base: `pkg/package_l152a_on_i6.diff`.** Six files are as above: `configs/scraper_6p2.json`, `utils/scraper_config.py`, `utils/scraper_transport_adapter.py`, `scripts/scraper_mask_saved_pages.py` and `tests/test_scraper_mask_saved_pages.py` with the same sums before and after; `tests/test_scraper_transport_adapter.py` is new with 423 lines, +423/-0, sha256 after `0e089040aadb407c0d3a6114828bb3fdf786bc151fd2eeffed32b3827b6e2d89`. Item 6 changes the other three before this package does, and its bytes were not among s829a's inputs; these three are checked by the git blob ids that the diff's index lines name, before and after, and the script prints their sha256 and line count after:

| File | +/- | Blob before | Blob after |
|---|---|---|---|
| `daily3_scraper.py` | 10/5 | `8448a27` | `51c4bdf` |
| `tests/scraper_u4_mutants.py` | 21/3 | `de96825` | `ac56b4a` |
| `tests/test_scraper_u4.py` | 57/6 | `477a878` | `9284a97` |

**Which form the script takes.** It looks at the base for a line beginning `class RealStager` in `scripts/stage_release.py` (the stage class the second form's test names as `U.SR.RealStager`) and, as a cross-check, a line beginning `def real_stager(` in `daily3_scraper.py` (the function the second form's hunk header names). Neither: the first form. Both: the second. One only: it stops. On `376c101` both counts are 0.

| Record | sha256 |
|---|---|
| `pkg/package_l152a.diff` (what you review if item 6 is not on the base) | `5d4130a4b3f11a81c726ad4d300e6528de526addf1ca24ac917156cd8756a94a` |
| `pkg/package_l152a_on_i6.diff` (what you review if it is) | `53610c7287afae140ec404cd8943a088af99a382bb45e97cc8518fa90e6e6093` |
| `pkg/delta_since_l133a.diff` (the fixes after the attack alone) | `84c781d89080a26f7d1774bc30e3a1ec61b4a140519895c2a34fdcaee1011dbd` |
| `pkg/mask_script.diff` (the masking part alone, the same two files as in the package) | `376169e5e743c3c188eb8866480d3c53e9f53075c70c7e7dba035538f3a5cf36` |
| `pkg/READY_l152a.md` | `9d76c21b3219199fb5e9ee7acd7eff1e5e0dbd46e1010e14d98a62ba2f051e93` |
| `pkg/DRY_RUN_PAGE.md` (the owner's page for the first dry run) | `fe89b97c05df2be83f059623f78dedac4021ba73b981f5f4e9c0707a0eb933da` |
| `att/ATTACK_l150a.md` | `dab68ea5b94dfc4a4abd516a47779dc06573e7a065ea32350e00a293fee7f57a` |
| `att/READY_l133a.md` | `589f73b070cba033edb8f7e7f7a47fcd650098b9fe92ab2f97b378c0d5688b87` |

## The attack

### l150a, on package l133a

- **Result line,** `att/ATTACK_l150a.md:27`: "BREAK 2, GAP 7, NIT 6. The connection itself holds. Off is off, all five settings are checked before the intake, each failure tried ends as it should, and the log equals what was sent."
- **What became of its findings** (by READY_l152a:32-45 and section "Limits"; nobody has checked l152a's fixes by attack):

| # | Finding, in short | Now |
|---|---|---|
| B1 | a page that forwards to another listed page is read under the first name; with two sites, case E, two wrong midday draws are staged with no notice | fixed as the attack wrote it (`utils/scraper_transport_adapter.py:55-57`); cases A to G by run: no wrong value, no false notice, case E stages 0 (READY_l152a:36) |
| B2 | packed text with its mark stays readable and the copy says `masked` | fixed: every form tried becomes `base00,0`, also in `.mhtml`; the word without a place, `atob`, or a long packed run is `NOT WRITTEN` (READY_l152a:37) |
| G1 | a number word cut by an invisible character, full-width or octal letters | fixed: those are taken out or made plain before the words are looked for |
| G2 | a missing or misspelt setting gives only `CONFIG_REFUSED: limits` | fixed: each is named (`missing:limits.user_agent`, `unknown:limits.user_agnet`) |
| G3 | two faults without a test (an unknown limit; `except Exception` in the adapter) | fixed: one test each, both planted faults caught |
| G4 | odd file names are `NOT WRITTEN`; a last `/` refused (and N3) | changed: written as `page_<place>` with its ending, printed; a last `/` taken |
| G5 | the rights of a copy untested; a pipe hangs the test run | fixed: a few test lines each |
| G6 | what a dry run leaves behind is not said | said in `pkg/DRY_RUN_PAGE.md` section 4 |
| G7 | exit 0 when every page fails | not changed; the owner's page says to judge by the page details (DRY_RUN_PAGE.md:38-45) |
| N1 | the head text of `daily3_scraper.py` says the transport is not on main | fixed (`:16-17`) |
| N2, N4, N5, N6 | a raw error when the adapter file is missing; `--addresses` follows a link above the log and prints a whole address; `&half;` and lengths stay; a time-out above the total time and a leading blank accepted | not changed (READY_l152a:90) |

- **Planted faults** (READY_l152a:71-72): the attack's list fitted to the new lines plus 18 new, 71 of 72 caught; the one left (A10) changes nothing in the log, as the attack found. U4's list on the item 6 tree: 179 of 179.

## Stated limits

From READY_l152a section "Limits" and the attack; they stand and are not asked again:

1. A draw can still stand in a masked copy as a picture, packed text under 12 letters with no mark, a word split by a tag, by `'se'+'ven'` or by a line end, a look-alike letter of another alphabet, "fifth" or "twenty", another language, or a drawn sign. READY: "Look at a copy before it is passed on."
2. Pages with squeezed scripts or keys can be refused though they hold no draw (12 of 120 package scripts, 1 of 25 web pages); how many November pages are refused is not known. This costs a page, not a draw.
3. After the mark, everything up to the next quote, bracket or MIME boundary goes; `base` and any two digits count as the mark.
4. A file with a plain name keeps it, digits included; two files under one name: the second is `WRITE FAILED`.
5. A run in which every page fails ends with exit 0 (G7). A listed address that always forwards fails in every run, and a failed page stops the "never drawn" skip for its dates (`utils/draw_source_decide.py`, rule 7; attack B1).
6. A dry run asks for every page again; there is no timer. The draws it shows count as known from then on (`predictions/outcome_known.jsonl`), and each page it could read stays as `..._CONTAINS_UNSEEN.raw` under `data/dataset_staging/dry_runs/runs/<run>/` (DRY_RUN_PAGE.md section 4).
7. The adapter is loaded before the `try` of `main()`: a missing adapter file gives a raw Python error (N2).

## Earlier Beta answers on this subject

| Review | Answer | This package |
|---|---|---|
| `X-FETCH-TRANSPORT_R1`, R2, R3 | R1 Q2 LIVE (an encoded separator took another path's robots permission), closed by R2 Q1 NO OBJECTION; R3: "No LIVE objection remains from R2" (`R3:54`); three THEORETICAL items deferred (`DEFERRED.md:65`, `:71-72`) | no transport line changes. The adapter calls `open_fetch_run` and `fetch` and maps `FetchError` to a code; the forward rule 9 stays the transport's |
| `X-FETCH-TRANSPORT_R1:7` | the 9:35 AM approval governs exact targets and counted redirects | the adapter adds one refusal on top: a forward between two listed pages, which rule 9 allows, is not filed under the first name (Q1) |
| `X-U4-SCRAPER_R1:36` (Q1, LIVE) | an overlapping fetch rechecked stored draws against sites (rule 1) | fixed in s739a and landed with U4 (row B230); not in this package, not asked |
| `X-U4-SCRAPER_R1:38` (Q3, NO OBJECTION) | continue and log locally | unchanged: a failed page never stops a run (G7) |
| `X-M1-ITEM6_R1:42-49` (Q1, Q2 LIVE; Q7b THEORETICAL, deferred) | the release path of item 6 | item 6 is not in this package; the second form only fits around it (Q5) |
| `X-6P2-SCRAPER_R3:12` | files marked `CONTAINS_UNSEEN` are not opened by a reviewer | the dry run keeps each read page under that mark; keep it so |

No Beta review answers the adapter, the forward refusal, the five new settings, or the masking script.

## Test results

No test was rerun for this request. What READY_l152a:58-72 says (one test process at a time, two threads; highest memory of a suite 75 MB):

| File | First form | Second form |
|---|---|---|
| `tests/test_scraper_transport_adapter.py` | 29 pass | 30 pass |
| `tests/test_scraper_mask_saved_pages.py` | 23 pass | 23 pass |
| `tests/test_scraper_u4.py` | 147 pass | 162 pass |
| `tests/test_stage_release_u3.py` | not run (item 6's) | 305 pass |
| `tests/test_scraper_fetch_transport.py`, `_attack_s536a`, `_s545a`, `_s553a` | 65, 26, 41, 47 (5 expected failures) | not run |
| `tests/test_scraper_fetch_transport_attack_s565a.py`, in pieces | 22 (1 expected failure) | not run |
| masking, random strings | 260,954 pieces of numbers and words: none left; 216,295 with a mark: none kept 8 packed letters; unmarked packed text of 12 letters or more, 6 kinds of 2,500: all refused | |

All on `1b618e0`. **Not run** (READY_l152a:103): `tests/test_scraper_fetch_transport_mutants.py` (no transport line changed), item 6's other suites on the joined tree (`test_dataset_release.py`, `test_owner_notice_b209.py`), the core list. These are for the landing proof.

## Questions

Frame (the owner's permanent directive, `CLAUDE.md`, top): what would stop the first dry run, or make it cost a draw or break a site's rules; not every thinkable failure. Allowed answers: `NO OBJECTION` · `OBJECTION` (with `LIVE` or `THEORETICAL`) · `SUGGESTION` · `NEEDS EVIDENCE`.

**Q1. A page that forwards.** The transport follows a forward to any listed page (rule 9, `utils/scraper_fetch_transport.py:63-67`) and refuses one out of the list (`REDIRECT_NOT_LISTED`); the adapter then refuses a page that came from another listed address (`utils/scraper_transport_adapter.py:55-57`), including one on another site, and charges the failure to the last request sent (`:58-60`). Is this the right place and the whole of it: can a forward still put one page's rows under another page's name, through the robots read, a forward to `/x/` (case G), or a cross-site forward to a listed page; and is it an extra rule on top of the 9:35 AM approval, or the approval kept?

**Q2. A wrong date or session.** A row's session comes from the page's reader or, for a page of one session, from that page's `session` entry in the settings (`utils/scraper_sources.py:13`, `:165-175`; `utils/scraper_config.py:136`, `:143`). With the forward refused, can any path of the package, or of the hand-over to the decide step, give a draw a wrong date or session; and is the case E test (`tests/test_scraper_transport_adapter.py:326-338`) enough to hold it?

**Q3. A value where it must not be.** Can a draw value reach a log, a notice, the terminal or a masked copy beyond stated limits 1 and 4: the request log (`records()`, `utils/scraper_transport_adapter.py:62-64`, then `utils/scraper_evidence.py:208-217`), a `CONFIG_REFUSED` or failure line (`utils/scraper_config.py:109-115`; transport rule 11), the masking script's output (`scripts/scraper_mask_saved_pages.py:192`, `:197-205`, `:217-219`), or the dry run's `..._CONTAINS_UNSEEN.raw` pages and known lines, given row B139 ("Nothing holding an unreleased draw value leaves VM101")?

**Q4. Politeness, the caps and a repeated run.** The adapter maps the scraper's limits one to one (`utils/scraper_transport_adapter.py:23-39`; `requests_at_once_per_host` has no counterpart, the transport sends one request at a time in the whole run); the four ruled waits cannot be set looser (`utils/scraper_config.py:31-32`); the caps are the owner's to fill. Every dry run reads each site's `robots.txt` again and every page again, and there is no timer (DRY_RUN_PAGE.md section 3). Can a site be asked more often, faster or with another text than the owner's settings allow; and does a second dry run need a second yes for the robots read that rule 8 calls "one-time"?

**Q5. The refit beside item 6.** In the second form `main()` keeps item 6's `own` and gives `Env` the transport (`pkg/package_l152a_on_i6.diff`, the `main()` hunk at its `@@ -770,7 +772,10 @@`), and `TestCommandWithBoth` lets a made-up command run reach the real transport class and the real stage class. Is the transport kept and the stager kept in that form, and is anything in the first form unsafe if item 6 lands after it (READY_l152a:51-56: `package_i6_on_l152a.diff`, not among these records)?

## Not asked

The page readers (to be redone on the masked pages), the owner's entries, his yes for the robots read and the run, item 6 itself, the landing proof, the text of rows B230 and B78, and hit rate. Your review is independent and not binding; the owner decides.
