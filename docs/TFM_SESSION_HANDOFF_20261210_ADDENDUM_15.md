# TFM session handoff 2026-12-10, addendum 15 (LIVE; adds to addenda 7-14)

18:27 PST. Main `3f1d274`, clean.

## s213a done and read (documents, 4.4 min), board state `read`
Worktree `20261210-180827-s213a`, `docs/drafts/scraper_6p2/READY_s213a.md` (sha `d4d1ac61...`).
- REV7 sha `8914846b...`: owner-decision line back in section 6.1 with his words; readings 4 and 6 and one-dataset answers 1 and 3 entered; 15 of 61 parts changed, 46 byte-identical.
- R2 request sha `db6cfc24...`: base `3f1d274`, current to-do line numbers, B132 as a row on main, new REV7 hash; 12 questions unchanged; the three s202a gaps listed.
- Protocol check against the written rules passed; not checked against `scripts/beta_relay.py`'s own validation (two commands touching it were denied; the relay itself validates on send).

Five points the agent listed, not guessed:
1. "The pointer" in owner answer 1: REV7 grades through the CANDIDATE pointer (grade comes before release; s199a's plan agrees). If he meant the release pointer, REV7 section 5.4 does not work as written. -> asked Michael 18:27 (lead recommends candidate pointer).
2. Owner answer 2 (resolved run set, no VM101 exception) is not a scraper rule; it belongs in the one-dataset plan. Lead agrees; it is in BRIEF_s209a.
3. Who runs `--release` each day: REV7 does not say; the scraper's own timer fetches and stages. -> asked Michael 18:27 (lead recommends: timer only fetches and stages; the WATCHER loop runs the release, per his answer 3).
4. "The hit rate decides" (11:03) vs "I say yes" (13:43): later answer governs the pointer move. Lead agrees. REV7 does not say what follows if he does not say yes, except the current lineage stays the baseline.
5. "Replaces my 12-07 19:33 answer": read as item 15 only (live draw ingestion). Lead agrees.

Scraper R2 relay: waits on Michael's two answers (then a one-line REV7 edit and hash refresh if needed) and his go. Main must not move between refresh and relay, or the base is refreshed again.

## Still running at 18:21
s209a (history builder + Step 3 guard), s211a (attack 5 B109), s212a (attack 5 B123), s214a (B94 winner-copy fix).
