# TFM session handoff 2026-12-10, addendum 23 (LIVE; adds to addenda 7-22)

19:40 PST. Main `3f1d274` + three unlanded scraper exchange files (checked 19:28).

## Michael was told "clear to land" at 19:27 (two commands, addendum 21). Not yet landed at 19:28.
**s222a (attack on the history builder + Step 3 guard) is HELD until he has landed**: its Step 3 test processes (`scripts_coordinator.py` in /tmp clones) make `owner_land.py` refuse. Launch after the landings: brief `BRIEF_s222a.md` is written; command:
`setsid nohup api-agent run --name s222a --kind attack --prompt-file ~/tfm_worktrees/_briefs/20261210/BRIEF_s222a.md --route subscription --model opus --worktree /home/michael/distributed_prng_analysis --max-turns 170 --cap 8 > ~/tfm_worktrees/_briefs/20261210/run_s222a.log 2>&1 < /dev/null &` (board agent entry already made). Same caution for any later landing: check `pgrep -f scripts_coordinator.py` first.

## Four agents read at 19:30 (board `read`)
**s209a (R1 shared history builder + R3 Step 3 guard, 70 min).** `20261210-180815-s209a/docs/drafts/one_dataset_b2_20261210/READY_s209a.md`, `DIFF_s209a.patch` (vs `3f1d274`), `SHA256SUMS_s209a`.
- Guard now runs before the preload, exits 3 with no ssh/scp/job; refuses other bytes, same bytes under another name, missing holdout. Normal run as on main, plus both history hashes in the run manifest.
- Builder writes the same bytes as Step 1; not called from any production route yet (that is R2). Verify now REQUIRES the run's dataset hash (lead agrees).
- 83 new tests incl. 52 mutants pass, also on a fresh copy of main + patch. 20 existing suites same as clean main; three already red there (`test_item4c_history_binding`, `test_item4_step2_reach`, `test_loop_entry_replay`).
- **Behaviour change:** loop with `--loop-histories pinned` and step2-apply off now stops at Step 3 until R4 is built (before: silently scored the old draws). Default loop mode unaffected.
- Limits: not run on the real dataset or rigs; the guard proves jobs read the given files, not that the files come from the run's dataset (R2).

**s218a (scraper REV8, 18 min).** `20261210-190104-s218a`: REV8 sha `12ee5cd95e267856...`; `CHANGES_REV7_to_REV8.md` 77 rows; `docs/exchange/to_beta/X-6P2-SCRAPER_R3_ALPHA_REPLY_rev8.md` sha `3820895c88c78121...`; `READY_s218a.md` (15 unsure points, list of untracked files Beta must be able to read).
- Alpha differs from Beta on Q1 (stricter: a published version always ends on an evening), Q3 (raw-page hash), Q4 (proof of origin only for keyless files), Q6 (no known lines for a failed run), Q10 b (no new lock).
- For B133: by reading, a candidate refused once for a non-final grade cannot be graded again today.
- Two owner confirmations asked 19:40: (1) after "seal damaged" does the release wait for him (REV8: notice, release, carry on); (2) does every backlog release need his yes or only the first (REV8 says every; his ruling names the first).
- **s223a** (check of REV8 + reply, launched 19:33) must finish before R3. Its "must fix" list is applied, hashes refreshed, files placed in main, then send.

**s219a (B123 last round, 20 min).** `20261210-190150-s219a/docs/drafts/step1_b123_20261210/`: `READY_s219a.md`, `PACKAGE_s219a.md` (staging steps), `package_s219a.diff`, `SHA256SUMS_s219a` (226 files), request `docs/exchange/to_beta/X-B123-SETTINGS_R1_...md` (eight questions).
- Break 8 fixed (each trial record stores the UTC offset; about ten lines). Open limits: clock set back between runs; DST change during a trial. Y1, Y2, Y8 caught; build file 101; attacks 33/46/60/66; random screen 24/24, 70/70.
- **s224a** (short attack on the break-8 change, launched 19:33). Then the lead stages `~/tfm_worktrees/b123-20261210` per PACKAGE_s219a.md and sends.

**s221a (B109 package description + request draft, 5 min).** `20261210-191331-s221a/docs/drafts/watcher_b109_20261210/`: `PACKAGE_s221a.md`, `READY_s221a.md`; request `docs/exchange/to_beta/X-B109-LIMITS_R1_...md` with two `[LEAD]` places (staging path, s220a result).
- Notes: the exit code of the `watcher_agent.py` command was in neither switch-off comparison (request asks Beta); the ruling file gives N=3 only for B129, for B109 it confirms a limit and names no number -> asked Michael 19:40 (confirm 3); two replaced tests need the lead's yes after s220a.

## Running at 19:35
s214a (B94 winner-copy fix, since 18:12 — long; check it is alive and progressing at the next check), s220a (sixth attack B109), s223a, s224a.

## Relay queue (standing go, sending only; one at a time; main clean first)
Owner's order is B94, B123, B109, scraper R3. B94 still waits on s214a + an attack; B123 will be ready first. Lead told Michael 19:40 it will send whichever is ready first to avoid idling, B123 likely before B94.
