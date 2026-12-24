# Corrections to the round 3 records (s653a, 2026-12-23)

The files named here are kept as their authors wrote them. Where they differ from the R3 request, the request is right.

## `READY_transport_r3.md` (s639a), in this folder

| It says | Now |
|---|---|
| Line 1: "READY TO RELAY: no, because no attack agent has read part (f) yet" | s645a attacked the whole delta: BREAK 0, GAP 5, NIT 2 (`docs/drafts/transport_r3_attack_20261223/ATTACK_s645a.md`) |
| "Base: aafa0c0..." | Built and attacked there. The review clone is at `6a0613e`; the two commits between change only `docs/exchange/` |
| "So the runner loses no detection here" (s630a's work, part b) | True only for the two faults it measured, a handshake *limit* and a read deadline 2 s too long. The runner does lose two late-return faults (request, Q6) |
| "It checks names, not bodies" (limits of part f) | Right but narrower than what was measured: a started test need not have run, and the file a class came from is not checked |
| "nobody else has read part (f)"; attack part (f) first (item 0 for the lead) | Done, by s645a |
| The review clone "does not exist yet" (item 2 for the lead) | You are reading this in it: `~/tfm_worktrees/ft-beta-r3-20261223`, HEAD `6a0613e` |

## `docs/drafts/transport_test_fixes_20261223/LIMITS_TEXT_for_R3.md`

Its section on the mutation runner leaves out the late-return faults, the same class name from another file, "started" is not "ran", a kill by a test that is
not on the list, and the expected-failure F2 test alone. The request states them.

## `READY_transport_test_fixes.md` (s630a), same folder

It is the record of the parts before the name check was built, and is not brought up to date.

## About `docs/drafts/transport_r3_attack_20261223/check_s653a/`

s653a's repeats of the attack and its runs on R2's package. `late_return`, `names`, `f2`, `delay` and `delay2` are the attack's own scripts from `../repro/`;
the other scripts have to be copied into `repro/` to run. In `rest_gap1.txt`, the `_FailedTest` errors (four names under each heading) are not tests: the
script also picked up test names that stand inside strings in the s565a file. No code changed.
