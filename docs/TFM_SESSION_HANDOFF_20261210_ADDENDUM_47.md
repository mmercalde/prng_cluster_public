# TFM session handoff 2026-12-10, addendum 47

Written 07:10 PST, 11 Dec 2026. Michael is up. Follows addendum 46; where they differ, this governs.

## Landed by Michael

- 07:05 `8e3ddf3` exchange: X-B94-COMPARE R2. It also carries the scraper R3 rows of `LEDGER.md` and `DEFERRED.md`, because both exchanges' rows were in those files.
- 07:06 `176137a` exchange: X-6P2-SCRAPER R3 (review and reply), landed in worktree mode from `~/tfm_worktrees/x6p2r3-20261211` because exchange mode refuses once the ledger row is at HEAD.
- Main is clean at `176137a`, in step with origin and public.

## Lead error and the rule from it

The 06:33 "clear to land" was wrong. With two exchanges unlanded at once, `owner_land.py --exchange` refuses each for the other's untracked files (DIRTY-PATH), and after the first lands the second is refused because its ledger row is already at HEAD.
**Rule: never let two exchanges wait unlanded at once.** Each relay's exchange is landed before the next relay is sent; if the owner is away, the next relay waits.
Workaround used: move the second exchange's files out, land the first; then land the second with `--worktree NAME <paths> -m "<message>"` from a folder under `~/tfm_worktrees/`.

## Still open for Michael (from addendum 45, items 2 to 6)

2. B109: land the package plus one test file and the patch file? (lead: yes)
3. B94 Q4: option D, and the `--regrade` line? (lead: yes, yes)
4. B123: ruling covers the settings file; no digest = damaged; hash record without file = "unavailable"? (lead: yes to all). Keep the study lookup? (lead: keep; see addendum 46)
5. Scraper: REV9 ready to read; open: source independence, `miner/` import, Q10(b).
6. One-dataset: go for its Beta relay; default-mode mismatch fails the step? (lead: yes, yes)

## Running

s251a (B123 attack 3, since 06:33). Check scheduled about 07:20.
