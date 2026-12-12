# TFM session handoff 2026-12-10, addendum 78

Written 2026-12-11 at 12:14 PST (`date` on VM101 read 12:13:06 one step before). Follows addendum 77. Main still `336063b` at 12:13 (Michael said at 12:11 he is landing the console package now).

## Owner 12:11 (verbatim in the ruling file, with a lead note)

1. "Console: landing now. Then the relays in my standing order: one-dataset R1, then B94 R3."
2. "B123: drop the study lookup. Five attacks and it keeps coming back; we move on. With no settings file and no checkpoint id the settings come out \"unavailable\". Fix point 2 (the wrong count) and point 6 (hand config) in the same round. No more fix rounds on the lookup. After this round: one short attack, then Beta R2. Tell me how many existing runs will now show \"unavailable\"."
3. "B137: yes to all five recommendations. On 3, if the jobs to re-score would not fit in the 120-minute limit, the run stops."
4. REV9: (1) a mark on VM101 under the stage's own lock; if the stage cannot tell, it waits, with the 30-minute notice. (2) a notice when an image has waited more than 24 hours, repeated every 24 hours. (3) "Widen the image check: the image waits while VM101 holds ANY unreleased draw, staged or not. Tell me if VM101 holds one most of the day, because then this blocks images too much." (4) "The backup skips any packed archive changed since the current stage began; it is picked up on the next run after release. Tell me if that cannot be done."

## Launched 12:12

- **s285a** (B123 fix round 5, budget 8, 200 turns): removes the study lookup outright; fixes the wrong count and the hand-config checks; closes the two test gaps; counts existing runs that will now show "unavailable" (total; with settings file; checkpoint id only; neither; of those, how many the lookup would have answered); writes the final R2 reply with one gap "LEAD: attack result". Then one short attack, then Beta R2 (his go is in item 2).
- **s286a** (REV9, documents only): enters (1) to (4) on s276a's file (sha `397fe1d9...`); answers his question in (3) with a table of the hours in a day VM101 holds an unreleased draw and ways out if it is most of the day (it does not choose); answers (4) by reading the backup script; gives replacement text for row B139.

## B137 answers recorded (for the row and the later build)

Stop on a rig where other draws were seen; cover `--step2-apply on`; re-score on localhost only, and if the jobs would not fit in the 120-minute limit the run stops; "check again" = localhost and the two history files; Telegram text with the next WATCHER change. To be added to row B137 in the next master-list pass.

## One-dataset R1 request: read by the lead (all lines new since the draft he read in full)

It matches the records. It names rows B135 and B137; B137 is on main only after the console landing, which comes first.

## Next, in order

1. When main shows the console commit and a clean tree: stage the one-dataset request into `docs/exchange/to_beta/`, stop the lane watcher (pid 494622 at 12:13), run `scripts/beta_relay.py` with nohup, write nothing else in the main tree.
2. During the relay: SER8 pull of `~/tfm_console_code` and a fresh copy with `RUNBOOK_SER8_CACHE_s275a.md` (SER8 is not the main tree), recording the commit.
3. After Michael lands the one-dataset exchange: B94 R3 (sha `da70105b...`).

## Running at 12:13 (from `ps`)

s284a (U1b build), s285a (B123 round 5), s286a (REV9).
