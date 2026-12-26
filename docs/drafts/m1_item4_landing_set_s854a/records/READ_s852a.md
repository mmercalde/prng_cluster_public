## Prior record

- **Searches** (this worktree, `534cc49`): `grep -n -i "item 4\b\|scraper" docs/TODO_CONSOLIDATED.md` (first 20 hits, start of each line only); `grep -rlEi` for `scraper_transport_adapter|mask_saved`, `host_waits|crawl.delay`, `base32|number word|packed text` over `docs/PROJECT_FILE_CATALOG.md`, `TB_RULING_*`, `PROPOSAL_*`, `CHAPTER_*`, `*_AUDIT.md`, `TODO_CONSOLIDATED.md`, `BACKLOG.md`, `LEADS.md`, `docs/exchange`: file names only; the two hits (X-FETCH-TRANSPORT R1 and R2 requests, for the second group) were not opened.
- **Decides or records the subject:** Beta's review X-M1-ITEM4 R1 (Q3, Q4) and READY_s850a, both in the inputs.
- **Labels:** the seven points, and a kill during a request: ALREADY RECORDED (Beta R1; READY limits). GAP 1 to 3 and NIT 1 to 4: NEW as far as searched; the earlier attack l150a was not in my inputs. CHANGES A RULING: none.
- **Not searched:** the owner's ruling files (Beta's line numbers taken over unchecked), the host, ser8, the private repository, any saved page, fetch log, draw or web page.

# READ s852a: M1 item 4, the correction s850a

Base: 534cc49. `sha256sum -c --quiet SHA256SUMS_lead`: no complaint. The package applies cleanly. I changed nothing in it.
Line numbers are those of the tree with the package applied. Probes and their output: `probes/` (`out_*.txt`). Proof and scratch folders: none left.

**Named test files**, once each, alone: masking 25, adapter 40, U4 162, all green, highest 70 MB. They hold no path into the real repository; their `data/` and `predictions/` paths all lie under a made-up temporary folder.

## The seven points

| Point | Closed | How shown |
|---|---|---|
| 1 packed value | yes, for readable ASCII; the stated limit is too narrow (GAP 1) | Beta's `ZHJhdzogNzMx` is refused; of 10,799 made-up ASCII texts at 8 to 16 letters the only passes were all zeros (NIT 1) |
| 2 file names | yes | `x?draw=731.html` is not printed |
| 3 count, hash, note | yes | seen in the command's output |
| 4 waits between runs | yes; one part has no working test (GAP 3) | crawl delay 60: the next run asks after 60 s |
| 5 second retry | yes | `utils/scraper_config.py:214`, its test |
| 6 only this run's pages | yes | 22 redirects to a withheld host: none reached it |
| 7 preview | yes | its test, `preview_made_up.txt` |

## BREAK
None.

## GAP
1. **The READY's limit on packed text is too narrow** (`scripts/scraper_mask_saved_pages.py:102,162-165`). It says 8 to 11 letters that are not ASCII. That holds for ordinary UTF-8 text (longest found: 11 letters without the `=`). These came out unchanged and are called masked:
   - UTF-16 text, up to 30 letters (`bgBvACAAOQAsADQALAAzACYA` is "no 9,4,3&");
   - digits as raw bytes, 12 and 16 letters (`BAUCBAUCBAUCBAUC` is 4-5-2);
   - text with a control character, 8 to 16 letters; one letter glued in front, up to 17;
   - base64 packed twice (8 letters), base32 (up to 24), base85.

   Number words in hex also stay readable: `seven` becomes `000000000e`, `one` becomes `0f0e00`. Digits in hex are gone. None of these is known to occur on the four sites. *Smallest action:* correct the sentence in the READY and the script's head; no code.
2. **Number words from ten up are not replaced** (`:30`). `<p>seven thirty-one</p>` becomes `<p>zero thirty-zero</p>`, "masked, 2 replaced"; `eleven`, `twelve`, `twenty` stay whole. This is plain text, so likelier than any packed form. The script says "zero to nine"; the READY's limits do not name it. *Smallest action:* add the words, or state the limit.
3. **No test guards that a stage and a dry run share one wait file** (`daily3_scraper.py:625`). With another file name for `--stage`, the adapter and U4 suites both stay green. The check meant for it, `tests/test_scraper_transport_adapter.py:309`, compares with "until minus 200 s" and cannot fail here. The code itself is right: stage, then dry run, then dry run kept the 60 s. *Smallest action:* one exact assertion.

## NIT
1. A packed draw of only zeros (`MDAwIHg=`, "000 x"; also a packed `zero`) passes unchanged (`:165` asks whether masking changes the text). Since every other packed number is refused, it tells the draw 000.
2. A damaged wait file gives the 120 s only to the hosts of the run that finds it, and is then rewritten without the others (`utils/scraper_transport_adapter.py:71,75`). Shown: extreme asked for 120 s; file damaged; a run without extreme stopped after 2 s; a run with extreme alone asked it 4 s after its answer. It needs all of these together.
3. A wait file that is a link to nothing counts as a first run, so no wait (`:68`). A link to a good file is read, then replaced by a plain file.
4. A saved page already called `page_04.html` and an odd name in fourth place collide: `WRITE FAILED`, exit 2, nothing overwritten (`scripts/scraper_mask_saved_pages.py:254`).

## Limits the READY already states, measured
- **Killed inside a request:** the next run asked that host 0 s after the killed request was sent, with a crawl delay of 60. So yes, a site can be asked too early in this one case. Saving once before each send would close it.
- **Clock one hour ahead:** asked 27 s after the last answer instead of 60. **One hour back:** the run waits 120 s, never longer.
- **Retry-After 999 or a date in 2100:** the next run asks after 120 s, the ruled limit, not what the site asked.

A run stopped in the 10 s wait before a second retry lets the next run ask after the 5 s gap; the READY does not say so. The site had asked for nothing there.

## Tried without finding anything
- **Waits:** killed right after an answer (60 s kept); Retry-After 30 and 100 with crawl delay 60 (60 and 100 s, the longer one); a wait file half written, of another version, not readable, linked to itself, not UTF-8, or with true, a huge or a hugely negative number (120 s, or 0 s for a time long past); two starts at once in two threads (never two requests at once, 60 s kept); a dry run between; a disk that is full in the middle (exit 4, the wait kept). The longest wait before a first request was 120 s; no wait was without end.
- **Pages of the run:** redirects from a page and from `robots.txt` to a withheld host, in 11 written forms each (capitals, port, http, last dot, `//`, `#`, user name); one host with two sources, one of them withheld or not due; a page of the same source past its last date. No request left for any of them. A robots redirect to another site that is due stays possible, as the READY says.
- **Second opening:** it lies before the intent line, not behind it. Made to fail with three kinds of error, in dry run and stage: exit 2 or 4, no request, no intent line, and the next stage was good. Every subset of the five pages that the first opening takes is taken by the second.
- **Private fields:** each of the four renamed, and five changes of form (milliseconds, a tuple, kept elsewhere, not read): the adapter tests go red every time.
- **Masking:** base64 with and without padding, url form, packed number words, blanks, `<wbr>` and quotes inside. An ordinary page of 1.7 MB passes in 2.8 s.

Not run: the mutation list, the transport's own tests, `test_stage_release_u3.py`, the core list. The READY's figures for web files and dictionary words were not repeated. Nothing here measures hit rate.

READ ITEM 4: BREAK 0, GAP 3, NIT 4; the seven points closed 7 of 7; ready for its landing set yes
