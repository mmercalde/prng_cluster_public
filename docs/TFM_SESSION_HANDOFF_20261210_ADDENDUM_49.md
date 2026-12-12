# TFM session handoff 2026-12-10, addendum 49

Written 07:35 PST, 11 Dec 2026. Follows addendum 48; where they differ, this governs.

## Owner 07:22 (verbatim in the ruling file)

"you are authoried to utilie the gpu whenever its required."
Standing authorization to use the GPU. The lead still tells him before each GPU run (contract: "Tell Michael before any GPU run"); it no longer waits for a go.

## Lead correction: the 300-draw gate test

At 07:15 the lead wrote that the gate test waits only for the card. That was wrong. Per s193c (addendum 2, section 3) it cannot run yet:
- The walk-forward driver refuses case R: the older-model arm (U1b) was never built (`scripts/diagnostics/e2e_walk_forward.py:1067-1069`).
- Also needed first: cadence tied to the block length tested; the calibration record; the 100-distinct-numbers rule settled; the config landed with apply off.
- Three owner questions from s193c: Q1 cadence (300 recommended; put to Michael 12-10 10:17, answer not found in the handoffs: check the ruling file); Q2 may it use the November thr3030 survivors instead of the outputs named in ruling R4 (CHANGES A RULING; recommended yes); Q3 may both arms fill pools to exactly 100 distinct numbers as a setting (recommended yes).
- With the GPU authorization, the one-retrain card measurement can run once a card-free slot and the inputs are ready; the try itself needs U1b built.

## Persistent workers, U-34 (b): design note now read in full by the lead

`docs/drafts/selfplay_u34_20261210/DESIGN_NOTE_U34B_s195a.md` (36 KB) and the Beta request draft, in worktree `20261210-102803-s195a`. Not on main. Batch of four questions sent to Michael at 07:35:
1. Recovery budget restarts after a completed trial (CHANGES A RULING, fact file 2.32 section 14 "cumulative across all episodes"). Lead: yes, option B (restart only on `trial_complete` with its own allocation id and an unseen run id).
2. Rig kernels: `per_trial` on the rigs, `keep` on the 3080 Ti, because lead L-7 (warm kernel path faulted 4 of 4 on the rigs) is open. Lead: yes.
3. First build: a trial that does not commit ends the study; a worker that dies between trials is not replaced. Lead: yes.
4. Go to send the design note to Beta for a design review (its own exchange, after the current queue). Lead: yes.
Also in the note for later: a rig starter in the backend is a new step 8 in the build order; five measurements owed (M1 to M5); `n_parallel` > 1 refused with an allocation.

## Running

s253a (B94 option D), s254a (B123 fix 4), s255a (one-dataset). s252a (B109 fresh-copy run) has finished; its report is read at the 07:40 check, then the landing is staged.
