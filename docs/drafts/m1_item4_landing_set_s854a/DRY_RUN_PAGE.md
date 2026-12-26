# The first dry run of the scraper (M1 item 4): the owner's page

It asks the real sites, writes no draw into the dataset, stages nothing and starts no pipeline run.

**Before it teaches anything:** the package is landed, and the four page readers are redone against the masked November pages. With
today's made-up readers every real page ends as `KEYS_NOT_PARSED` and is not kept. The one script that masks is
`scripts/scraper_mask_saved_pages.py SOURCE_DIR NEW_TARGET_DIR NAME [NAME ...]`; look at each copy before it is passed on.

**1. What you fill in**, in `configs/scraper_6p2.json`:

| What | Where | Note |
|---|---|---|
| The four sites and their pages | `sources`, `host` and `pages` | **The final address only:** the one the browser shows after loading. A page that forwards elsewhere fails in every run. Each page: `{"path": "/...", "from": "YYYY-MM-DD", "to": null, "session": null}`; `session` is `"midday"` or `"evening"` when the page lists only that one |
| The text a site sees | `limits.user_agent` | plain text, no `#`. Fill it in **last**: while it is null nothing is fetched |
| Requests, whole run / one site | `run_request_cap`, `host_request_cap` | with 5 pages on 4 sites, 27 and 9 cover the worst case |
| Seconds for a time-out / a whole request | `timeout_seconds`, `request_deadline_seconds` | a suggestion of this job, not a ruling: 20 and 60 |
| Largest page in bytes | `max_page_bytes` | a suggestion of this job: 5000000 |

Already set by your rulings: 5 s between two requests to a site, two retries (5 s, then 10 s), 120 s as the longest "try later", 60 s as the longest crawl delay.

A missing, unknown or wrong setting is named, all of them at once, and nothing is asked.
Your yes is also needed for the one-time read of each site's `robots.txt`, and for the run itself.

**2. The command**, on VM101:

```
/home/michael/venvs/torch/bin/python /home/michael/distributed_prng_analysis/daily3_scraper.py
```

With `user_agent` still null it asks nothing and prints the preview: read it first. With it filled in, **the same command goes out at once.**
The preview with made-up addresses (shortened):

```
[dry-run] PLAN_ONLY: 5 page(s); nothing is fetched. Not set: limits.user_agent, limits.max_page_bytes
[dry-run]   official-1 official.example/api/recent
[dry-run]   lotterycorner-1 corner.example/daily-3/2030/midday
[dry-run]   limits.host_request_cap: 9
[dry-run]   limits.max_page_bytes: NOT SET
[dry-run]   limits.min_gap_seconds: 5
[dry-run]   limits.run_request_cap: 27
[dry-run]   limits.user_agent: NOT SET
[dry-run]   waits before a retry, in seconds: 5, then 10
```

Check: the addresses are the ones you gave; under "Not set" stands only `limits.user_agent`; the caps and waits are the ones you want.

**3. What it asks for.** For each site `robots.txt` once, then each listed page once; at least 5 seconds between two requests to one site.
Five pages on four sites: 9 requests. Only after a time-out, a lost connection, a server error or a "try later" answer does it ask again, at most twice: 27 at worst.
Every further dry run asks for everything again, but it first keeps to the wait a site asked for in the run before; it can stand still up
to 120 seconds before its first request. There is no timer.

**4. What it leaves behind**
- `predictions/outcome_known.jsonl`: one line that the run began, one known line for each draw the pages showed, one closing line. **Those draws count as known from then on.**
- `data/dataset_staging/dry_runs/runs/<run>/`: the reports, the request log, and each page it could read as `..._CONTAINS_UNSEEN.raw`. These raw pages hold draws; nobody opens them who may not see a draw.
- `data/dataset_staging/marks/host_waits.json`: until when each site is to be left alone. Leave it where it is.
- `data/dataset_staging/dry_runs/marks/`, and possibly notices and disagreement records beside it.

**5. How you judge it.** Not by the exit code: a run in which every page fails also ends with 0. Look at each page (this prints no draw):

```
/home/michael/venvs/torch/bin/python -c "import json,sys;[print(p['source'],p['path'],p['outcome'],p['detail'],p['keys']) for p in json.load(open(sys.argv[1]))['pages']]" <FULL_PATH_OF_THE_RUN_FOLDER>/stage_report.json
```

Good: every page says `read None` and a number of draws above 0. `REDIRECTED_TO_OTHER_PAGE` or `REDIRECT_NOT_LISTED`: the listed address is not the final one.
`BAD_STATUS`: the site refused or the page is gone. `KEYS_NOT_PARSED`: the reader does not fit the page. `ROBOTS_DISALLOWED`: the site does not want this page read.
