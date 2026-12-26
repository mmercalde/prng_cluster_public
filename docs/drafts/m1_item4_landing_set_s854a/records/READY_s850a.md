## Prior record

- **Searches** (this worktree, `534cc49`): `grep -n -i "item 4\b\|scraper" docs/TODO_CONSOLIDATED.md` (start of each hit only); `grep -rlEi` for `scraper_transport_adapter|mask_saved`,
  `host_waits|across runs|crawl.delay` and `synthetic fixture|page_NN` over `docs/PROJECT_FILE_CATALOG.md`, `TB_RULING_*`, `PROPOSAL_*`, `CHAPTER_*`, `*_AUDIT.md`, `TODO_CONSOLIDATED.md`,
  `BACKLOG.md`, `LEADS.md`, `docs/exchange`: file names only, those files not opened. No hit for the first group.
- **Decides or records the subject:** Beta's review X-M1-ITEM4 R1 (Q3, Q4), READY_l152a, ATTACK_l150a (N4), the comment on the ruled waits in `utils/scraper_config.py:29-32`.
- **Labels:** the seven points: ALREADY RECORDED (Beta R1). NEW: `difficult` would count as packed text if letters outside ASCII were taken (measured, so only ASCII is). CHANGES A RULING: none.
- **Not searched:** the ruling files (Beta's line numbers in them are taken over unchecked), the host, ser8, the private repository, any saved page, fetch log, dataset or web page.

# READY s850a: M1 item 4, Beta's two live objections closed

Base: 534cc49830e7b9c5d0c2c2f75f3557e34f4b3d46
Proof and scratch folders: none left. `sha256sum -c SHA256SUMS_lead`: no complaint. The package applied cleanly on the base.

**What the scraper can do now that it could not:** a second run keeps to the wait the site asked of the first; no redirect leads to a source that is not due or is held back;
the preview shows how often and how fast it will ask. The masking script refuses short packed values and prints no replaced file name.

| Point | What changed | Test |
|---|---|---|
| 1 | 8 letters or more (`=` counts) that unpack as base64 to plain readable text with a digit or number word: `NOT WRITTEN`. Looked for in the page as it was, escapes undone (`scripts/scraper_mask_saved_pages.py:154,168,202`) | `test_scraper_mask_saved_pages.py:208` |
| 2 | A replaced name shows only as `page_NN` (NN: its place in the command), also when refused (`:250-254`). `--addresses` cuts what follows a `?` and refuses a log under a linked folder (`:272,277`) | `:300`, `:363`, `:376` |
| 3 | `masked, N replaced` for each file, the script's sha256 once, and `MADE_UP_PAGES.txt` beside the copies (`:243-260`) | `:227` |
| 4 | `data/dataset_staging/marks/host_waits.json`, one file for dry runs and stages, under the run lock (`utils/scraper_transport_adapter.py:50-119`, `daily3_scraper.py:624`). No file: first run. Not readable: 120 s for every site of the run. Never above 120 s, or the set gap if that is longer | `test_scraper_transport_adapter.py:289` (class) |
| 5 | With two retries, a ceiling below twice the start is refused (`utils/scraper_config.py:214`) | `:256` |
| 6 | The run is opened again behind the plan with its own pages only (`daily3_scraper.py:624`); the early check of all settings stays | `:363` (class) |
| 7 | The preview lists every limit or `NOT SET`, and the waits before a retry (`daily3_scraper.py:595-602`); of `user_agent` only whether it is set. See `preview_made_up.txt` | `:270` |

**Tests** (one process at a time, highest 71 MB): masking 25, adapter 40, U4 162, all green. On the code of l152a the new tests are red for every point.
Planted faults: U4's list 179 of 179 killed; 18 of my own in the new lines, all caught. No test file holds a path into the real repository; their `data/` and `predictions/` paths lie in a made-up temporary folder.
**Ordinary pages still pass:** the test pages, and 603 of 605 web files on this machine that passed before (the two hold `PERIOD==` in a script).
Of 63,429 dictionary words, refused: none in small letters, 7 with a capital (`Michelle`), 65 in capitals (`TUNGSTEN`). How many November pages this costs is not known.
Not run: the transport's own tests (its file is unchanged), `test_stage_release_u3.py`, the core list.

**Everything else in Beta's review**
- Prior record, two delegated decisions missed: true; points 3 and 7.
- Q1, no objection: true. A robots redirect to another listed site is still followed when that site is due in this run: stated limit.
- Q2, no objection: true. A page that shows wrong labels under an unchanged address is not noticed: stated limit. The paired control for case E is not added.
- Q3, a person's look is no safeguard: true. The forms below stay a stated limit.
- Q3, raw pages, quarantine and disagreement files hold draws, also after a dry run: true, by design; stated limit. Backup is B139.
- Q4, 27 and 9 requests assume no extra hops: true; the caps stop the rest.
- Q5, the two first patches do not fit together: true; this package is one whole on the base.
- Not true: none.

**Limits**
- A masked copy can still hold: a picture; packed text under 8 letters (`NzMx`); packed text of 8 to 11 letters that is not ASCII; a split word; other languages. A plain file name (`draw731.html`) is kept and printed, and a path in `--addresses` too, because the settings need it.
- A kill during a request loses the wait of that one request. A clock set forward shortens a wait. After a failed robots read the gap is the set one again.
- If `host_waits.json` cannot be written, the run ends before any request (exit 4).
- The adapter reads and sets four private fields of the transport (`_host_...`, `_closed_hosts`), so that the transport stays as landed; the tests fail if they are renamed.
- A run can now wait up to 120 s before its first request to a site.

**What turns it on:** the owner's entries in `configs/scraper_6p2.json` (`user_agent` last), and the page readers fitted to the masked pages.
**Condition before the first real read: the owner's word for the pages, the sources and repeated reads.** A yes for one run covers that run only. Nothing is built for it.
Still open: the owner's landing. Nothing here measures hit rate.

ITEM 4: seven points closed 7 of 7; not true 0; transport file changed no; named suites green yes
