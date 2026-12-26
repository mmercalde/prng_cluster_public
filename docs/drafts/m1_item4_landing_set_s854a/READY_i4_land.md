## Prior record

- **Searches:** `grep -rlE` for `scraper_transport_adapter|mask_saved`, `host_waits|across runs`, `X-M1-ITEM4\b`, `M1 item 4\b`, `number word` over `docs/PROJECT_FILE_CATALOG.md`, `TB_RULING_*`, `PROPOSAL_*`, `CHAPTER_*`, `*_AUDIT.md`, `TODO_CONSOLIDATED.md`, `BACKLOG.md`, `LEADS.md`, `docs/exchange`, on `534cc49` and (three of them) on `56a15b1`.
- **Decides or records the subject:** Beta's review X-M1-ITEM4 R1 and its request (on main, `56a15b1`); to-do rows B230, C25, B78; the papers in `records/`. The other hits (`host_waits|across runs`: three older files) were not opened.
- **Labels:** the package, Beta's points, the four places: ALREADY RECORDED (`records/`). NEW: a kill inside a `robots.txt` read keeps only the set gap. CHANGES A RULING: none.
- **Not searched:** the ruling files (RF numbers are taken from the papers, unchecked), the host, ser8, the private repository, any saved page, fetch log, draw or web page.

# READY: M1 item 4, the scraper joined with the fetch transport

Base: 73cac8b7482b327ca28a813ca84bd29321c015bb (open mark: the inputs and this clone hold only the short form; the lead fills it in). Built on `534cc49830e7b9c5d0c2c2f75f3557e34f4b3d46` plus `main_534cc49_to_56a15b1.diff`.
Proof and scratch folders: none left.

**What TFM can do now:** fetch the pages that show the draws, politely, and decide from several sites which draw is right, once the owner has filled in the addresses and the page readers fit the pages. It can also turn saved pages into copies without any number, so that the readers can be written without anybody seeing a draw.
**It lands with no address set, so it fetches nothing.**

## How it behaves towards a site
- It says who it is, reads `robots.txt` first and keeps to it. One request at a time in the whole run.
- At least 5 seconds between two requests to a site, or longer if the site asks. At most two retries, after 5 and 10 seconds.
- What a site asked for holds for the next run too. It is saved before each request, before each wait and after each answer. A wait above the ruled limit (60 s crawl delay, 120 s "try later") closes the site for that run.
- No redirect leads to a source that is not due or is held back. A page that answers under another address than the one asked for is not read.
- The preview shows every limit and the waits before anything is asked.

## Beta's five answers (X-M1-ITEM4 R1)
- **Q1, a page under another name:** no objection; the check stays as built.
- **Q2, date and session:** no objection; the paired control Beta suggests for case E was not added, and a page with wrong labels under an unchanged address is not noticed.
- **Q3, values and masking:** objection, LIVE, true; closed in s850a (short packed values are refused, no replaced file name is printed, count, script hash and note are written).
- **Q4, politeness and repeated runs:** objection, LIVE, true; closed in s850a (waits hold between runs, the retry cannot be shortened, held-back sources are not reached, the preview shows the limits); the kill inside a request is closed here.
- **Q5, item 6 on this base:** no objection; the package is one whole on the base.

Beta has not seen the fixes. s852a read them: BREAK 0, GAP 3.

## The four places of s854a

| Place | Change | Red before, green after |
|---|---|---|
| 1 number words | ten to nineteen, twenty to ninety, `hundred`: `seven thirty-one` is now `zero zero-zero` | `test_words_from_ten_up`: 229 of its checks red. Of 104,078 dictionary words only those built on these numbers change; `often`, `tension`, `Tennessee`, `weighty` come out as before |
| 2 packed text | the sentence below, also in the script's head | no code |
| 3 one wait file | an exact assertion, 60 s | with another file name for a stage: 27 s, red (the old assertion stayed green) |
| 4 killed inside a request | five lines in the adapter: the wait is saved before each send | `test_a_run_killed_inside_a_request_keeps_the_wait`: 0 s before, 60 s now. A save takes 1 to 3 ms (longest seen 15) |

Place 4 puts a small function around the sender, so `test_the_defaults_are_the_real_parts` now calls it and sees the real sender answer, where it compared the type. Nobody has attacked these four places.

**Tests on the final text**, one process at a time: masking 26, adapter 41, U4 162, all green; U4's fault list 179 of 179 caught; highest memory 71 MB. Not run: the transport's own tests (its file is unchanged), `test_stage_release_u3.py`, the core list.

## Limits
- **A masked copy can still hold a number** as: a picture; base64 of under 8 letters; base64 of text that is not plain ASCII (8 to 11 letters; as UTF-16 up to 30), of digits as raw bytes, of text with a control character (to 16), with a letter glued in front (to 17), of only zeros, or packed twice; base32 (up to 24 letters) and base85; a number word in hex; a split word; other languages; `first`, `third`, `fifth`, `twentieth`, `dozen`; `ten` glued to small letters (`sixten`). None of the packed forms is known to occur on the four sites.
- **A run killed inside a `robots.txt` read** leaves only the 5 s gap, because that run does not know the site's delay yet. Inside a page request the full wait holds, counted from the moment it was sent.
- A clock set forward shortens a wait; set back, the run waits 120 s at most. A run may wait up to 120 s before its first request.
- If a save fails just before a send, nothing is sent, but the log and the caps count it as a lost connection. If saving goes on failing, the run stops.
- The raw pages, quarantine and disagreement files of a run hold draws, by design. A run in which every page fails still ends with 0.

**The four nits of s852a, no code:**
1. A packed draw of only zeros passes unchanged, which tells the draw 000.
2. A damaged wait file gives the 120 s only to the sites of the run that finds it.
3. A wait file that is a link to nothing counts as a first run.
4. A saved page already called `page_04.html` and an odd name in fourth place collide: `WRITE FAILED`, nothing overwritten.

## What turns it on, step by step
1. The November pages are masked with `scripts/scraper_mask_saved_pages.py`, and the four page readers are fitted to the copies. Today's readers fit made-up pages only.
2. The owner fills in the addresses and limits in `configs/scraper_6p2.json`, `user_agent` last, and reads the preview.
3. The owner's own yes for the first real read: the pages, the sources, repeated reads. A yes for one run covers that run only. Beta (Q4, citing RF:5389) also names a report before the read and a notice of the hour.
4. The dry run of `DRY_RUN_PAGE.md`.
Staging real draws comes after that and has its own switch (item 6, `configs/real_stream.json`).

## Landing
25 paths, none by hand: no path is in `GOVERNED_FILES` (`scripts/gate12_parity_gate.py:174-185`) or on the hand list (`scripts/owner_land.py:86-87`). Beta's review, its request and the ledger line are already on main.
To-do: `python3 todo_edit_i4.py IN OUT --date <day> --prev <last landing> --final`. It adds no row, so the numbers that items 26, 27 and 19 take do not matter.

Commit message (proposal):
> M1 item 4: the scraper is joined with the fetch transport (utils/scraper_transport_adapter.py): polite reads that keep a site's wait from run to run, and scripts/scraper_mask_saved_pages.py makes saved pages free of numbers; no address is set, so nothing is fetched (Claude l133a, l152a, s850a, s854a; attack l150a, read s852a BREAK 0; Beta X-M1-ITEM4 R1, its two live objections closed; rows B230, C25, B78 noted; record docs/drafts/m1_item4_landing_set_s854a)

Nothing here measures hit rate.
