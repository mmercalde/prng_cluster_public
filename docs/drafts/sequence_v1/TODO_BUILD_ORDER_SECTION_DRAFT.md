# DRAFT section for `docs/TODO_CONSOLIDATED.md`: "Build order (owner)"

Draft by a Team Alpha task agent, 2026-11-29, at main `e29271d`. Not landed. The owner decides whether and where it
goes into the TODO. It copies two owner records that live under `logs/e2e_session/`, which is git-ignored
(`.gitignore:92`), so the sequence is not in the public repository today. Full answer to Beta:
`docs/drafts/sequence_v1/ALPHA_ANSWER_BETA_SEQUENCE_20261129.md`.

## Prior record

Searches: `ls logs/e2e_session/ | grep OWNER_`; `/bin/grep -rln -E 'ORDER OF WORK|several tree models per card' docs/`;
`/bin/grep -n -E 'item [4-7]|Phase 3A|F6|R-22' docs/TODO_CONSOLIDATED.md`; `git log --oneline -40`.
Found: `logs/e2e_session/OWNER_RULING_next_work_20261126.txt:22-33` (the to-do list) and
`logs/e2e_session/OWNER_RULING_architecture_reference_20261128.txt:2-3` (the build order). Repo docs cite pieces of the
list (for example `docs/drafts/selfplay_nn_v2/DESIGN_SELFPLAY_NN_20261127.md:48`) but none holds it whole.
Labels: every row is ALREADY RECORDED; the section itself is NEW text; it CHANGES no ruling.
Not searched: hosts, ser8, private branches, project files outside the repo.

---

### Build order (owner)

Two owner records set the order. Item numbers are the to-do list's; "pos" is the place in the 2026-11-28 order.

- To-do list, 2026-11-26 16:07 PST (`logs/e2e_session/OWNER_RULING_next_work_20261126.txt:23`; 1b `:30`; item 5 `:27`).
- Build order, 2026-11-28 16:14 PST, quoted: "1 Step 5 guard; 2 Step 0 repair; 3 item 4 (Step 2 settings reach Steps 3
  and 5); 4 NEW: Step 6 writes the pool and Chapter 13 grades it; 5 item 6 loop wiring; 6 item 7 widened to the
  standing walk-forward gate on back draws; item 5 (trees in parallel) after."
  (`logs/e2e_session/OWNER_RULING_architecture_reference_20261128.txt:2`). 16:28: "Build the smallest version of each
  link that makes the loop run, then let runs drive changes." (`:3`)

"Fleet" = a live run on the fleet. None of these items has had one.

| Item / pos | What | Status | Anchor |
|---|---|---|---|
| 1 / — | LL-7 signed attribution; LL-8 attribution-cycle script (observe-only) | LANDED `43caf0b`, `a85adb1`. Beta X-LL7-LL8 R1. Fleet: none | next_work `:32-33` |
| 1b / — | Step 6 refuses an NN without its scaler | LANDED `8128dcb`. Beta X-1B-STEP6-NN R1. Fleet: none | next_work `:30` |
| 2 / — | Unit W: why-report runner, WATCHER trigger (off), flag names its model | LANDED `689bc2b`, `14815a7`, `2b03fe8`. Queue half deferred (ll78_plan `:5`). Fleet: none | `docs/drafts/unit_w/` |
| 3 / — | Selfplay trains the NN (lane 1); lane 3 moved to item 6 | LANDED `5c0e8d2`. Beta X-SELFPLAY-NN R1-R3. Next: Phase 3A research (row `:119`). Fleet: none | `OWNER_RULING_item3_scope_20261127.txt` |
| — / 1 | Step 5 old persistent-worker/vmap path refuses | LANDED `fcd2aeb`. Beta X-STEP5-VMAP-GUARD R1-R3 | `docs/drafts/step5_vmap_guard_v1/` |
| — / 2 | Step 0 (TRSE) repair, first piece of item 6 | LANDED `435a46b`. Beta X-STEP0-TRSE-REPAIR R1-R3. VM101 landing refresh: four fields match. Fleet: none | row `:133`; `logs/e2e_session/step0_landing_refresh_20261129T025917Z/` |
| 4 / 3 | Step 2 settings reach Steps 3 and 5 (`--step2-apply`, default off) | v1 LANDED `4135951`; 4b LANDED `e29271d` (Beta X-ITEM4-STEP2 R1-R2). OPEN: 4c history binding (stopped 16:59 for VM101 memory, relaunch after the memory change; lands before the first counted `on` run, owner 2026-11-29); piece C, the four NN settings + Ch6 B3 (= R-22); off-vs-on walk-forward = first acceptance case of the item 7 gate (lead, owner-delegated 2026-11-29). Fleet: none | `OWNER_RULING_item4_scope_20261128.txt`; `docs/drafts/item4_v1/` |
| — / 4 | Grading link: Step 6 seals the pool, Chapter 13 grades it; W2 inside | ACTIVE. Not landed; fix 5 in flight. Beta X-GRADING-LINK R1 (Q1, Q4 LIVE); R2 not sent. Owner: fix 5 `--record-training-input` default | `OWNER_RULING_grading_link_20261128.txt`; `docs/drafts/grading_v1/` |
| 6 / 5 | Loop wiring: Steps 1-6 as one loop under WATCHER; Step 0 switches (a), (b) (row `:134`); lane 3 (LL-12-14, CD-17) | NEXT. Plan written (s15a), not sent to Beta; four owner questions. Not built | `OWNER_RULING_item3_scope_20261127.txt`; row `:134` |
| 7 / 6 | Walk-forward, widened to the standing walk-forward gate on back draws | NOT BUILT. No plan. Scope and acceptance: owner. First run ruled earlier: 01_sieve_on vs 00_base (`OWNER_RULINGS_pending_list_20261124.txt:25`) | architecture_reference `:2` |
| 5 / after | Step 5 trees in parallel, as many as fit (card or all cores); measure first | NOT STARTED | next_work `:24-27` |
| 8 / not placed | Practice streams | NOT STARTED. Q1 yes; Q2-Q5 not asked; place in the order: owner | `OWNER_RULINGS_pending_list_20261124.txt:8` |

Not numbered (recorded elsewhere): R-22 (plan s15b, unsent), D-23/G11, G7-G9/LL-16, Phase 3A (row `:119`), TRSE F6
(row `:134`), outcome-known log (plan s15c, unsent), scraper 6-P2 (separate track). Chapter 14 diagnostic-guided
learning research comes after item 7 and needs R-22, D-23/G11, G7-G9/LL-16, items 6 and 7 (row `:122`).
