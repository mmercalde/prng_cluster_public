# TFM session handoff 2026-12-10, addendum 77

Written 2026-12-11 at 12:03 PST (`date` on VM101 read 12:01:42 two steps before). Follows addendum 76. Main still `336063b`, clean: the console landing has not been run. No word from Michael since 09:52.

## s273a finished (B123 attack on fix round 4): NOT ready for Beta R2; report read in full

Report: `docs/drafts/step1_b123_20261210/ATTACK_s273a.md` in worktree `20261211-091517-s273a`. Package hash matches, applies cleanly on `336063b`; none of the six files hand-landed (`agents/contexts/window_optimizer_context.py` included).

Breaks:
1. The draft reply's claim "each wrong-settings case needs three rare events" is untrue for L1 and L2: one event (the study file vanishing during publication) or two (clock set back plus a failed settings write) publish the look-alike's threshold, in the publishing run itself.
2. A wrong forward or reverse count is published with no look-alike and no warning, when constant skip found nothing and only one stored copy exists. No limit lists it.
3. "A clock set back is not damage" lets a look-alike through the study lookup, though the trial's own intact record shows the clock step. A small change closes it (tested as a patch in the test only).
4. Wider look-alikes (all need the settings file absent): a repeat of a crashed run publishes the first run's study, trial number and start time; a trial that ran both skip modes is accepted for rows of a one-mode generation (score 12 beside a count of 8); a trial from a study recorded for another generator is accepted.
5. Stored facts never compared: a third copy of the survivor count; the study's generator and dataset; the seed range of a mixed study.
6. Hand-written `--config-file`: bad window fields (NaN, 0, -4, 12.7, reversed skips, unknown sessions) reach the sieve call (main does the same); a Step 1 file written by main is replayed at the default threshold, not its recorded one (kept on purpose by the package; Beta should hear it).
7. L8 wider than stated: one renamed copy of an unrelated study blocks every lookup.
Held: no over-refusal (20 healthy runs; 379 real trials read-only); swapped records between two trials refused 4 of 4; thresholds never reach the sieve outside 0 to 1; `latest_trial` never raised. Suites: build 435; stage 1 46/46 and 45/45; random screen 24/24 and 76/76 (workers lowered to 2). Mutants: 11 of 17 red; two real test gaps (bad reverse threshold in a hand config; the result's reverse count). Peak 7 processes (limit 8); one slip: two pytest runs side by side for about 4 minutes.

**The pattern, for Michael's decision (asked 12:03):** this is the fifth attack on B123 (s240a, s246a, s251a, s273a after fix rounds 1 to 4, plus Beta R1 with 4 LIVE). Every settings break in every round goes through the study lookup used when there is no settings file and no checkpoint id. He ruled 07:10: keep the lookup "unless the attack says otherwise". The attack agent recommends keeping it with fixes. The lead recommends dropping it: with no settings file and no checkpoint id the settings come out "unavailable" (his 23:55 rule: "Never guess past damage"), because each round has found new look-alike cases and the lookup is a guess by resemblance. Cost of dropping: old runs without a settings file show "unavailable" where the lookup would often have been right. Point 2 (the count error) and point 6 need their own fixes either way.
No fix round 5 is started until he answers, since the answer decides its scope.

## Running at 12:02 (from `ps`)

s284a (U1b build, since about 11:35). Nothing else.

## Waiting on Michael

Console landing (or "relay first"); the B123 lookup decision; five B137 questions; four REV9 points. Both relays (one-dataset R1 sha `809fe87b...`, B94 R3 sha `da70105b...`) are final and held behind the console landing.
