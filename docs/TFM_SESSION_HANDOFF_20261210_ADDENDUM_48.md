# TFM session handoff 2026-12-10, addendum 48

Written 07:20 PST, 11 Dec 2026. Follows addendum 47; where they differ, this governs. Main is clean at `176137a`.

## Owner rulings at 07:10 (verbatim in the ruling file and on the board)

1. "B109: yes, land with the extra test file and state it in the record. Before the land, run that test file and the suite it registers into, in a fresh copy, and record the result. No need to rerun the full 2.5-hour proof. The switch stays off."
2. "B94: yes. Build option D with the one-line regrade fix, attack it, then Beta's last round."
3. "B123: yes to all three readings. Keep the study lookup unless the attack says otherwise."
4. "Scraper REV9: I will read it later today. Send me the three open questions as a batch with your recommendations."
5. "One-dataset: yes to the Beta relay and to failing default-mode runs on a mismatch. Add the "what to do next" line to each failure message before the switch goes in."

## s251a (B123 attack 3), read in full: not ready for Beta round 2

- Healthy runs fine: 20 of 20, clean resumes 8 of 8, storage round trips hold; threshold boundaries hold; the failed-write reason leaks nowhere.
- The "every stored fact agrees" rule is only partly built: a changed score, trial number or start time is published with no warning (`window_optimizer_bayesian.py:761`, `:586`); several damaged or missing facts are ignored (`:621-625`, `:666-712`); a study file whose result and parameters disagree on window size is skipped before any trial is judged (`:972`), letting a look-alike's 0.31 out; `--config-file` replay checks the recorded threshold, not the typed one the sieve uses (`window_optimizer.py:1527`, `:1735`); `latest_trial` copies a damaged threshold (`:457`).
- All of the wrong-settings cases need the settings file and digest lost, or rows from a resumed checkpoint.
- The attack does not say to drop the study lookup; per ruling 3 it is kept.

## Launched 07:14 (four in parallel; total test-process budget 22)

| Agent | Lane | Job |
|---|---|---|
| s252a | B109 | Fresh-copy run (BASE and NEW clones at `176137a`): `tests/test_why_report_flags.py`, `tests/why_flags_mutants.py`, and the B109 file; writes `FRESH_COPY_s252a.md` for the landing record |
| s253a | B94 | Builds option D (hardened D2), the score-read stop, Q6, the shim change, the `--regrade` line, all design tests and mutants, the full fault sweep; drafts the round 3 reply |
| s254a | B123 | Fix round 4 (s251a's four items); over-refusal is a break; drafts the round 2 reply |
| s255a | One-dataset | "Copies are gone" text, a what-to-do-next sentence on every failure, then the default-mode fail switch; route check; drafts the Beta round 1 request (thread X-ONE-DATASET) |

## Order of relays (one unlanded exchange at a time)

1. One-dataset R1 (owner go 07:10), after its attack.
2. B94 R3, last round (owner: "attack it, then Beta's last round").
3. B123 R2: needs a fresh go.
Each exchange is landed by Michael before the next relay is sent.

## Scraper

REV9 (worktree `20261211-021709-s244a`, sha `ba57afd8...`) waits for Michael's read. Three-question batch sent to him at 07:20: item 4 source independence (decide after the dry-run reports), item 7 one import from `miner/` (yes; K3 does it on main), item 23 Q10(b) (lead: the release does not wait; own outcome, notice, released as not counted, backlog closed; use `children.jsonl` to tell the cases apart where it can).

## Next check about 07:40.
