## Prior record

The searches of r7 and their labels are in `READY_U4_r7.md`, "Prior record", the r7 note: run at `1965846` over the file catalog,
`TB_RULING_*`, `PROPOSAL_*`, `CHAPTER_*`, `*_AUDIT.md`, the to-do list, `BACKLOG`, `LEADS` and `docs/exchange`. **ALREADY RECORDED**: B209
landed (row B209); the transport landed (row C25's note at `c33d31d`); the notice lock has no time limit (limit 1, owner point 11, the
request to Beta, line 90). **NEW**: limit 27's disposition (advisor 2026-12-24 8:26 AM, given in the order s774a) and limit 30 (the question
Q1 of the build brief of M1 item 6, third piece, l071a, not on main). **CHANGES A RULING**: nothing. Not searched: VM101's other folders,
SER8, the Kamrui, the private repository, the live ruling file, git objects off main.

# CHANGES_r7: every change of `READY_U4_r7.md` against `READY_U4_r6.md` (s774a, 2026-12-24)

r6 is `set/READY_U4_r6.md` of s747a (sha256 `0997777f57591c19682524e8e638b35bb9b54517869a6ff1d5835b94694a1fe3`, 360 lines). The blocks
below are made by `difflib` from the two files, so they hold every changed line, old and new, word for word. No line of the scraper,
no test and no line of `package_u4_land.diff` changed (`cmp` with s747a's: equal). Nothing here measures hit rate.

| # | Where | What and why |
|---|---|---|
| C1 | Prior record | New r7 note: the base, the package unchanged, what changed on main, the searches and the labels |
| C2 | Base | The new base `1965846`; the two imported files that changed (`utils/owner_notice.py`, `scripts/stage_release.py`) and, call by call, why U4's calls keep their meaning; `.gitignore` lines 199 and 203. r6's base text is kept, marked "r6 (on `7495239`)" |
| C3 | Base, folders | The proof and scratch folders of r7 |
| C4 | Result | The transport is on main since `c33d31d` but not wired to U4; the opening text of `daily3_scraper.py` (line 16) still says it is not on main |
| C5 | Result | B209 has landed (`1965846`, row B209 at `:508`, DONE); "lands before" becomes "landed before" |
| C6 | Proof | New r7 row: apply check on `1965846`, sha256 the same, `.gitignore` line 203; no test run |
| C7 | Limit 1 | One added sentence: the notice-file lock still has no time limit; B209 left it unchanged (`utils/owner_notice.py:1535`) |
| C8 | Limit 27 | The stage-lock line numbers at `1965846` (`:506, 728`) beside r6's (`:315, 537` at `7495239`) |
| C9 | Limit 27 | "Stated as a limit; the advisor decides." becomes "Stated as a limit, advisor 2026-12-24 8:26 AM." |
| C10 | Limits | New limit 30: U4's look for a running image takes the stage lock itself, so a caller that holds it always gets "cannot tell"; read in the code |
| C11 | NOT BUILT A.1 | The transport is on main; its entry and U4's call are named; the adapter is still to be built |
| C12 | How I worked | New section for r7 |

Limits: 29 in r6, 30 in r7. Every limit of r6 stays, with its words, except the two changes to limit 27 (C8, C9) and the sentence added
to limit 1 (C7).

### C1. after r6 line 2 -> r7 lines 3-19 (inserted)

Old (r6): nothing; the text is new.

New (r7):

```text
> **r7 (s774a, 2026-12-24): the landing set refitted on the new main `1965846`.** Text only. `package_u4_land.diff` is byte for byte
> r6's (sha256 `1309d23b…f286ca`) and applies on `1965846`; the ten files it writes have the same sha256 as on `7495239`. Since `7495239`,
> B209 and eight other commits landed (`git log --oneline 7495239..1965846`: nine commits). Of the files U4 imports, two changed:
> `utils/owner_notice.py` (B209) and `scripts/stage_release.py` (M1 item 6). Every call U4 makes keeps its meaning (section "Base").
> Limit 27 now says how it was decided (advisor 2026-12-24 8:26 AM); limit 1 says that B209 left the lock wait as it was; limit 30 is new
> (U4's look for a running image and a caller that holds the stage lock). The fetch transport is on main now (`c33d31d`), not wired to U4:
> the Result and NOT BUILT A.1 say so. Every change of this text, old and new, is in `CHANGES_r7.md`. **No test was run for r7.**
> r7 searched at `1965846`, scope the file catalog, `TB_RULING_*`, `PROPOSAL_*`, `CHAPTER_*`, `*_AUDIT.md`, the to-do list, `BACKLOG`,
> `LEADS` and `docs/exchange`: `git grep -lE "s774a|s747a|u4_land_20261224|READY_U4_r"` two files (Beta's review and its request,
> both about `READY_U4_r4.md`); `git grep -lE "X-U4-SCRAPER"` three files (`LEDGER.md`, the request, the review); `git grep -nE "8:26 AM"`
> nothing; `git grep -lE "image_look|ImageWait|item 6, part 3|RealStager"` (with `docs/drafts`) nothing; row B209
> (`docs/TODO_CONSOLIDATED.md:508`) read: DONE this commit, `1965846`. B209 landed, the transport landed, the notice lock without a time
> limit (limit 1, owner point 11): **ALREADY RECORDED** (row B209; row C25's note at `c33d31d`; this READY). Limit 27's disposition and
> limit 30: **NEW** (the advisor's ruling of 8:26 AM and the question in the build brief of M1 item 6, third piece, l071a, are not on main).
> **CHANGES A RULING**: nothing. r7 did not search: VM101's other folders, SER8, the Kamrui, the private repository, the live ruling file,
> git objects off main.
>
```

### C2. r6 lines 31-32 -> r7 lines 48-65 (replaced)

Old (r6):

```text
Base: 74952394c6bab7cb41b2b538484d4bd4f6da1906 (r6, `git rev-parse --short=7 HEAD` = `7495239`, checked first). `package_u4_land.diff`
applies there (`git apply --check`, a `git archive` tree). Since r5's base `53e23ae` no file of the package, no file it imports
```

New (r7):

```text
Base: 1965846e4886f8b75b5f44b0763b8305bd457f61 (r7, `git rev-parse --short=7 HEAD` = `1965846`, checked first). `package_u4_land.diff`
applies there (`git apply --check`, a `git archive` tree), and the ten files it writes have the sha256 they had on `7495239`
(`landing_table.txt`). From `7495239` to `1965846` two files U4 imports changed (`git diff --name-only`):
- `utils/owner_notice.py` (B209). U4 calls `append_owner_notice(path, notice)` (`daily3_scraper.py:274`, `utils/scraper_guards.py:162, 506`),
  `build_notice(code, written_by=..., **fields)` (`daily3_scraper.py:274, 320`, `utils/scraper_guards.py:162, 506`) and its tests
  `read_owner_notices(path)` (`tests/test_scraper_u4.py:257`), and reads `OWNER_NOTICES_NAME`, `RETIRED_CODES`, `NoticeValidationError` and
  `NoticeWriteError`. Names, arguments and return values are unchanged (`append_owner_notice` still gives True for written, False for
  already there). What changed: a memory or stack error inside `append_owner_notice` or `read_owner_notices` now comes out as
  `NoticeWriteError` (`NOTICE_WRITE_FAILED`, `utils/owner_notice.py:342-343`) and no longer as the raw `MemoryError` or `RecursionError`; a
  read gives no partial list. U4 catches all four in each place (`daily3_scraper.py:276`, `utils/scraper_guards.py:164, 509`) and treats
  them the same: the notice is not written and is kept or retried. So the meaning for U4 is the same. `build_notice` and the four names
  are not in B209's diff. B209 also took `child_journal` from the fields `notice_for_output` keeps; U4 does not call `notice_for_output`.
- `scripts/stage_release.py` (M1 item 6). U4 imports only `stream_paths(root)` (`daily3_scraper.py:138`). Its body and the names it uses
  are the same bytes at both bases; its keys are unchanged.
`pool_contract.py`, `utils/draw_source_decide.py`, `utils/staged_label.py` and `miner/dataset_authority.py` did not change. `.gitignore`
got three lines for M1 item 20; U4's two lines are still there once each (`data/dataset_staging/` at line 199, `!/configs/scraper_6p2.json`
at line 203). r6 was at 74952394c6bab7cb41b2b538484d4bd4f6da1906.
r6 (on `7495239`): Since r5's base `53e23ae` no file of the package, no file it imports
```

### C3. after r6 line 35 -> r7 lines 69-69 (inserted)

Old (r6): nothing; the text is new.

New (r7):

```text
Proof and scratch folders of r7: `/tmp/s774a_tree.fDmQ` (one `git archive` tree: the apply check, the sha256 and the greps), `/tmp/s774a_todo.1wgC` (the to-do script tried on a copy) and two copies of `scripts/stage_release.py` (`/tmp/s774a_sr_7495239.py`, `/tmp/s774a_sr_HEAD.py`), all removed at the end of s774a.
```

### C4. r6 lines 74-76 -> r7 lines 108-111 (replaced)

Old (r6):

```text
U4 is still built **in part**. It is complete for made-up pages and cannot fetch or stage anything real: the transport
and U3's writer are not on main, and the page addresses, layouts and limits are not decided. As shipped, a dry run fetches
nothing and `--stage` is refused before any request.
```

New (r7):

```text
U4 is still built **in part**. It is complete for made-up pages and cannot fetch or stage anything real: the fetch transport
is on main since `c33d31d` (`utils/scraper_fetch_transport.py`) but U4 is not wired to it, U3's writer is not on main, and the page
addresses, layouts and limits are not decided. As shipped, a dry run fetches nothing and `--stage` is refused before any request.
The opening text of `daily3_scraper.py` (line 16) still says the transport is not on main; no code line changes in this order.
```

### C5. r6 lines 78-79 -> r7 lines 113-115 (replaced)

Old (r6):

```text
**Row B209 lands before U4** (Beta's reminder; `docs/TODO_CONSOLIDATED.md:490` at `7495239`, OPEN, "Built after B205 lands; lands before the scraper is wired to the module"): the notice writer turns memory and stack
errors into its one fixed failure. U4 calls that writer, and B209 is not in this package.
```

New (r7):

```text
**Row B209 landed before U4** (Beta's reminder): `1965846`, row B209 (`docs/TODO_CONSOLIDATED.md:508` at `1965846`) reads DONE. The
notice writer now turns memory and stack errors into its one fixed failure. U4 calls that writer; B209 is not in this package. What it
changes for U4's calls is in "Base": nothing in their meaning.
```

### C6. after r6 line 119 -> r7 lines 156-156 (inserted)

Old (r6): nothing; the text is new.

New (r7):

```text
| **r7:** `package_u4_land.diff` at `1965846`, `git archive` tree | `git apply --check` clean; applied, the ten files have the sha256 and line counts they had on `7495239`; `.gitignore` holds `!/configs/scraper_6p2.json` once (line 203). **No test run in r7** |
```

### C7. after r6 line 146 -> r7 lines 184-185 (inserted)

Old (r6): nothing; the text is new.

New (r7):

```text
   **r7:** U4's notice-file lock still has no time limit, as stated in the request to Beta; B209 left it unchanged (the writer waits
   with a plain `fcntl.flock(lock_fd, fcntl.LOCK_EX)`, `utils/owner_notice.py:1535` at `1965846`).
```

### C8. r6 lines 239-239 -> r7 lines 278-278 (replaced)

Old (r6):

```text
    start, and uses that list to the end. A release takes the stage lock (`scripts/stage_release.py:315, 537`), not the scraper's run lock,
```

New (r7):

```text
    start, and uses that list to the end. A release takes the stage lock (`scripts/stage_release.py:315, 537` at `7495239`; `:506, 728` at `1965846`), not the scraper's run lock,
```

### C9. r6 lines 246-247 -> r7 lines 285-286 (replaced)

Old (r6):

```text
    run began. Reading the pointer again before the pages are compared would narrow the window, not close it. **Stated as a limit; the
    advisor decides.**
```

New (r7):

```text
    run began. Reading the pointer again before the pages are compared would narrow the window, not close it. **Stated as a limit,
    advisor 2026-12-24 8:26 AM.**
```

### C10. after r6 line 260 -> r7 lines 300-312 (inserted)

Old (r6): nothing; the text is new.

New (r7):

```text

New in r7 (s774a, read in the code at `1965846`):

30. **U4's look for a running image takes the stage lock itself, so a caller that already holds that lock always gets "cannot tell".**
    U4's own test holds this: `test_cannot_tell`, case "lock held" (`tests/test_scraper_u4.py:1277-1285`).
    `ImageWait.look` (`utils/scraper_guards.py:468-485`) opens its own handle on `<root>/predictions/stage_release.lock` and asks for it
    with `fcntl.LOCK_EX | fcntl.LOCK_NB`; a refusal is an `OSError` and the answer is `CANNOT_TELL`. That is the same file as
    `PC.file_lock(stream_paths(root)["lock"])` (`STAGE_LOCK_REL`, `daily3_scraper.py:55`, `scripts/stage_release.py:125`;
    `pool_contract.py:387-389`), and two handles of one file conflict also in one process (`pool_contract.py:394-395`). U4 hands this `look`
    to U3 as `image_look` (`daily3_scraper.py:673`), so a writer that calls it while it holds the stage lock never gets `CLEAR`, and by the
    brief's rule (not `CLEAR`: `WAITS`, nothing written) it would never write a version file. The question is in the
    build brief of M1 item 6, third piece (l071a, section 2, "Q1"). The real `--stage` (M1 item 6, third piece) must bring its own look;
    until then real stages are refused anyway (`STAGER_NOT_LANDED`, `daily3_scraper.py:558-559`; `main` builds `Env()` with no stager, `:743`).
```

### C11. r6 lines 294-294 -> r7 lines 346-349 (replaced)

Old (r6):

```text
1. The real transport (`TRANSPORT_NOT_LANDED`); it needs a small adapter.
```

New (r7):

```text
1. The real transport (`TRANSPORT_NOT_LANDED`); it needs a small adapter. **r7:** the transport is on main since `c33d31d`; its entry is
   `open_fetch_run(settings, *, send, clock, sleep, record)` (`utils/scraper_fetch_transport.py:1801`), and U4 asks for
   `transport.open_run(limits, allowed)` (`daily3_scraper.py:445`) and builds `Env()` with none (`:743`). The adapter is still to be built;
   whether the two fit beyond their names was not read here.
```

### C12. after r6 line 361 -> r7 lines 417-427 (inserted)

Old (r6): nothing; the text is new.

New (r7):

```text
## How I worked (r7, s774a)

- First command `git rev-parse --short=7 HEAD`: `1965846`. Input check in `~/s774a_inputs`: `sha256sum -c --quiet SHA256SUMS_lead`, rc 0,
  nothing printed.
- No test, no python file of the repository and no program of the repository was run. One `git archive HEAD` tree in
  `/tmp/s774a_tree.fDmQ`, outside every repository; in it `git init`, `git apply --check` and `git apply` (no commit), `sha256sum` and
  `/bin/grep`. My own script `apply_todo_u4.py` was tried on a copy of the to-do file in `/tmp/s774a_todo.1wgC`. All removed at the end.
- No commit, push, branch or stash; no `git remote`, `config` or `clone`; no network and no ssh. No dataset, pointer, draw, ledger or key
  file was opened. Refused: one shell append (a `cat >>` here-document) to this file; it was not retried in the shell, and the same text
  was written with the file editor. Nothing was killed for memory. In the worktree I wrote only under `docs/drafts/u4_landing_set_s774a/`.

```
