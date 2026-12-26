BUILT: yes

# l152a: M1 item 4, corrected after the attack l150a

Base: 1b618e0bde8a5a4752203b67549a982239a3d367
Proof and scratch folders: none left.

**What TFM can do now that it could not before:** once the owner has filled in the addresses and limits, one command fetches the real pages politely
and decides on the draws. A page that forwards to another page no longer puts a draw under the wrong name. With the committed settings nothing is fetched.

**For the person who fills in the addresses: list the final address only,** the one the browser shows after loading; an address that forwards fails in every run.

## Prior record

**Searches run** (this worktree, `1b618e0`):
- `grep -nEi "scraper_transport_adapter|mask_saved|REDIRECTED|base64"` over `docs/PROJECT_FILE_CATALOG.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`,
  `docs/LEADS.md`: one hit, `TODO_CONSOLIDATED.md:584` (row C22, scratch records); only the start of that row was read.
- `grep -rlEi "scraper_transport_adapter|mask_saved|REDIRECTED_TO|redirect"` over `docs/exchange`, `docs/TB_RULING_*` (holds `TB_RULING_REQUEST_*`), `docs/PROPOSAL_*`,
  `docs/CHAPTER_*`, `docs/*_AUDIT.md`: many files, by the common word "redirect". File names only; these files were not opened.
- `grep -n "B230\|B78 \|B209" docs/TODO_CONSOLIDATED.md`: B78 (line 403), B209 (534), B230 (552).
- The inputs: ATTACK_l150a, READY_l133a, both packages. `sha256sum -c --quiet SHA256SUMS_lead`: no complaint.

| Item | Label |
|---|---|
| B1, B2, G1 to G5, N1, N3 | ALREADY RECORDED (ATTACK_l150a) |
| Item 6 changes the same file | ALREADY RECORDED (ATTACK_l150a, section 6) |
| Item 6's command tests would get the real sender from `main()` once both are on main | NEW, closed in the refit |
| `--stage` needs the settings at `<root>/configs/scraper_6p2.json`; with `--config` elsewhere the real stage refuses | NEW, a limit of item 6 (`scripts/stage_release.py`, `_check_source_decision`) |

Nothing here CHANGES A RULING. **Not searched:** the ruling files, the host, the ser8 archives, the private repository, the saved pages and fetch logs, any web page.

## The points

| Point | Result |
|---|---|
| 1. B1, the refusal | Done as the attack writes it: `_Run.fetch` compares host and path of the page that answered; else the code is `REDIRECTED_TO_OTHER_PAGE`. The old test is turned round. Cases A to G by run: no wrong value, no false notice. Case E stages 0 draws (before: 2 wrong ones). Case G reads the page once |
| 2. B2 and G1, packed text and split words | Every form of the table with the mark becomes `base00,0`, also the `.mhtml` part. The word base64 without a place, `atob`, or a long run of packed letters: `NOT WRITTEN` with the reason. Invisible characters are taken out, and full-width, mathematical and octal-written letters made plain, before the words are looked for |
| 3. G2, names of settings | Each missing and each unknown key is named (`missing:limits.user_agent`, `unknown:limits.user_agnet`), at the top, in the limits, the sources and the pages, together with every other bad one. An odd key text shows as `?` |
| 4. G3, two faults without a test | One test each: an unknown limit; a program fault that must stop the run. Both faults planted again: caught |
| 5. G4 and N3, names and the last `/` | Such a file is written as `page_<its place in the command>` with its ending; the output says `masked as page_02.html`. A last `/` is taken |
| 6. N1 | The two sentences are corrected |
| 7. Item 6 beside it | Below |
| 8. The owner's page | `DRY_RUN_PAGE.md` |

Also, a few test lines each: the rights of a copy (G5), and a pipe that hangs now fails its test.

**Item 6 beside it.** On top of item 6, two hunks no longer fit, both in `daily3_scraper.py`: the head text (lines 13 to 21) and the first lines of `main()`. All others fit.
In the refit `main()` gives `Env` the transport, and item 6's lines then give it the stage. One test lets a made-up command run go through the real transport class and the real
stage class to a candidate; only the sender, the clock and the output are stand-ins.

| Lands first | Then apply |
|---|---|
| item 6 (`package_i6_land.diff`) | `package_l152a_on_i6.diff` |
| this item (`package_l152a.diff`) | `package_i6_on_l152a.diff` (one file more than the order names) |

Both orders give the same files, compared byte by byte. **Do not land `package_i6_land.diff` and `package_l152a.diff` together as they are.**

## Tests

One test process at a time, two threads. Highest memory of a suite: 75 MB.

| File | On this item | With item 6 |
|---|---|---|
| `tests/test_scraper_transport_adapter.py` | 29 pass | 30 pass |
| `tests/test_scraper_mask_saved_pages.py` | 23 pass | 23 pass |
| `tests/test_scraper_u4.py` | 147 pass | 162 pass |
| `tests/test_stage_release_u3.py` | not run (item 6's) | 305 pass |
| `tests/test_scraper_fetch_transport.py`, `_attack_s536a`, `_s545a`, `_s553a` | 65, 26, 41, 47 (5 expected failures) | not run |
| `tests/test_scraper_fetch_transport_attack_s565a.py`, in pieces | 22 (1 expected failure) | not run |

**Planted faults.** The attack's list, fitted to the new lines and with 18 of my own: 71 of 72 caught. The one left (A10) changes nothing in the log, as the attack found.
Three of these were caught only after I had added or sharpened a test. U4's own list, with two new entries, on the tree with item 6: 179 of 179 killed; 18 entries near the settings also on this item alone.

**Masking, random strings:** 260,954 of pieces of numbers and words: none left. 216,295 with a mark and pieces of packed text: none kept 8 packed letters (three quarters are refused).
Unmarked packed text of six made-up kinds of 12 letters or more, 2,500 each: all refused. A 3.4 MB page takes 5 s.

**Paths, looked at before running:** no test file named above holds `/home/michael/distributed_prng_analysis`. U4's and the adapter's files lie under `tempfile.mkdtemp(prefix="u4test_")`
(`tests/test_scraper_u4.py:190`), the masking tests' under `mkdtemp(prefix="mask_test_")` (`self.top`), s565a's under `mkdtemp` (`:407`, `:489`), `test_stage_release_u3.py`'s under pytest's `tmp_path`.

## Limits

- **A draw can still stand in a masked copy** in these forms: a picture; packed text under 12 letters without any mark (`"NzMx"` is `731`); a word split by a tag, by `'se'+'ven'` or by a
  line end; a letter of another alphabet that looks the same; "fifth", "twenty", other languages; a drawn sign such as a card. Look at a copy before it is passed on.
- "Packed" is judged by how often large and small letters change. Pages with squeezed scripts or keys can be refused though they hold no draw: of 120 script files of installed Python packages
  tried, 12 were refused for this or for the word base64 or `atob`; of 25 web pages, 1. How many November pages are refused is not known.
- After the mark, everything up to the next quote, bracket or MIME boundary goes, sometimes more than the packed text.
- `base` and any two digits (`base16`, `database20`) count as the mark, because digits are masked first. This too costs a page, not a draw.
- A file with a plain name keeps it, digits included. Two files that end up under one name: the second says `WRITE FAILED`.
- Inside `floor_log_changes_handled` a bad entry is still named by its number, not by its key.
- Not changed: N2 (a missing adapter file gives a raw Python error), N4, N6, G7 (exit 0 when every page fails; the owner's page says how to judge).

## Said openly

- One piece of U4's fault list ran out of time and was killed, and left a planted fault in a scratch tree. I found it by comparing with a fresh build, put the file back and ran the piece again.
  This worktree was not touched.
- Near the end other jobs filled the disk; `test_scraper_u4.py` ran into its time limit, and the tool moved the next run (the same file on the item 6 tree) to the background by itself.
  I stopped it. Both were run again with the temporary folder in memory: 3 s and 4 s, green.
- Scratch trees got an empty `git init`, so that patches could be tried there. No commit, push, branch or stash; no contact with any site.

## Still open

- Beta, then the owner's landing. `docs/PROJECT_FILE_CATALOG.md` and rows B230 and B78 at landing.
- Not run: `tests/test_scraper_fetch_transport_mutants.py` (no transport line changed), item 6's other suites on the joined tree (`test_dataset_release.py`, `test_owner_notice_b209.py`), the core list.
- Before the dry run: the readers, and the owner's entries.

Nothing here measures hit rate. TFM is judged only by whether its pools hit more often than k/1000 on draws the sieve never saw.
