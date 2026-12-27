**What TFM can do now:** every draw of a practice run gets really random pools beside TFM's own, sealed before the draw is revealed and graded by the same grader, and the console shows TFM, the random control and mathematical chance over the same draws.

# READY: random control pools, on in practice, never for real draws (row B239)

Base: e1cc0bec661c720add80a435b88f0e83f7f96bd5 (M1 items 16 and 18 are on it).
Proof and scratch folders: none left (`/tmp/s902a_vFjN` and `/tmp/s906a_DPNh`, removed).
**Landing:** the ordinary way. Nothing here is under `agent_manifests/` or `miner/`, nothing is governed. `watcher_policies.json` is ignored by name but tracked, so no `git add -f`.

## Prior record

- **Searches** on `b749211`, again on `e1cc0be`: `grep -niE "random.?control|control pool"` over `docs/exchange/LEDGER.md`, `DEFERRED.md`, `TODO_CONSOLIDATED.md`, `PROJECT_FILE_CATALOG.md`, `BACKLOG.md`, `LEADS.md`; the records beside this file hold the wider searches.
- **ALREADY RECORDED:** the function and its specification (`records/READY_l229a.md`), Beta's objections (`docs/exchange/from_beta/X-RANDOM-CONTROL_R1_BETA_REVIEW.md`), their corrections, the reader's points. **NEW:** the landing form, the page's words, and that a link in the control's folder costs the control alone (s906a). **CHANGES A RULING:** none.
- **Not searched:** `logs/` (owner rulings), the hosts, SER8, the private repository, the other draft folders.

## On in practice, not for real draws

- `watcher_policies.json` ships `random_control` with `mode` `practice`. The next practice run that is set up after the landing has it by itself; a run that exists keeps its own settings.
- **A real draw cannot get it:** only the practice runner calls the program, the runner demands a practice marker, and the program checks the marker and the stream again (`scripts/practice/random_control.py`, test `test_a_real_draw_cannot_get_it`). Beta and s901a found no way to one.
- Nothing that trains, decides, approves or releases reads the control's folder.

## Beta and the readers

Built by l229a; read by l231a (BREAK 0, GAP 4), its corrections taken in. Beta `X-RANDOM-CONTROL` R1, 2026-12-26. There is no second Beta round.

| Point | Corrected by | Read by |
|---|---|---|
| Q1 LIVE: a control folder that cannot be opened stopped the practice run | s897a | s901a: Beta's own case is closed, two states made by hand were not; closed by s906a, see below |
| Q2 LIVE: a control program left behind sealed after the reveal | s897a: the kernel ends it with its runner | s901a: closed |
| Q3 LIVE: grades of another run were paired, coverage was lost, one torn line blanked all | s897a | s901a: closed |
| Q4 (20 seconds) and Q6 (the page's words): no objection | - | - |
| Q5: stop after three hangs in a row, a suggestion | **not taken** (the advisor's word of 2026-12-26, 12:13 PM, as the order of this job names it) | - |

s901a: BREAK 0, GAP 1, NIT 3, "can land yes". Of its proposals this set takes the words (`import_practice.py`, `app.js`, their test lines): the reason when no master seed can be read (NIT 1), "no draw has a comparable grade of both" (NIT 2), and "No counted random control for: ...", which does not name again a draw that was named as left out (NIT 3; two lines of page code).

**Its change to the look-through goes in too, narrowed (s906a).** Beta's text, posted by the owner 2026-12-26 2:24 PM: "Random control pools. An observational control failure should not unnecessarily stop the practice experiment. Preserve filesystem protections, but determine whether the existing failure-handling mechanism can safely mark the control as unavailable and allow the primary experiment to continue."

- The runner's look-through passes over the run's own control folder, named by its full path. The control program itself refuses a link in its place, a link in it, and a file in it with more than one name, and says "not recorded"; the run goes on.
- s901a's lines passed over that name below any folder called `predictions`; so a link at `predictions/random_control` of the workspace was let through (tried). With the full path it is refused.
- Every other link in the workspace or the private folder still ends the run, `predictions` itself included. The console still refuses what leads out of the experiment's folder.
- Tests: `test_a_link_in_the_controls_folder_costs_the_control_alone` (five states, red before; all three draws released, TFM's files as without the control), `test_every_other_link_still_ends_the_run`.

## Limits

- A second name of one of TFM's own files inside the control's folder still ends the run: that file then has two names, and TFM's files are guarded as before.
- A control that hangs costs up to 20 seconds a call, two calls a draw; 300 draws of nothing but hangs are 200 minutes.
- A start that hangs is tried once more: up to 40 seconds, also at a restart.
- When a runner is killed, the control program's last write came at most 0.016 ms after its claim was free (200 kills); a new runner needs 560 ms. Linux only; a stalled disk was not measured.
- A control folder lost in mid-run gets no new seed: no control for the rest of that run.
- A pool size from which TFM abstained has no control for that draw.
- The page compares the sizes 20, 100 and 300, and compares recorded hashes without computing them anew.
- One random control fluctuates by itself.
- Steps 3, 5 and 6 were stand-ins in the tests; the first real practice run with it has not been played.

## Landing

The package applies without a shift on `e1cc0be`; the sums in `landing_list.txt` hold there. The to-do edit needs row B238 beneath it, which is on main. The paths are in `landing_paths.txt`. Results on this tree, and what is owed, stand in `PROOF_LIST_random_control.md`; of `test_practice_loop_item54.py` only the link cases were run here, the whole file by s897a on its own package.

Nothing here measures hit rate. TFM is judged only by whether its pools hit more often than k/1000 on draws the sieve never saw.
