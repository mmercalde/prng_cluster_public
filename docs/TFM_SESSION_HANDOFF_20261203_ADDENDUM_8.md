# TFM session handoff, 2026-12-03, addendum 8 (selfplay reconciliation; run 1 tomorrow)

Written 21:10 PST, updated 21:14 PST, by Claude (Team Alpha lead). Read addendum 7 first; this adds the evening.

## State

- Main = origin = public = `f66b534` ("docs: selfplay reconciliation ...; TODO section 0 corrected ..."), landed by Michael 21:12. Before it: `c513ffc` (X-SELFPLAY-DESIGN R1 and R2 exchange files), landed by Michael 21:04. Tree clean.
- Rigs off. Zeus and VM101 up. No agents, no relay running. Nothing is waiting for Michael's hand.
- In the repo now: `docs/drafts/item6_v1/RECONCILIATION_SELFPLAY_20261203.md` (12 sections; section 12 is Beta's round 2 corrections and governs where it disagrees with the sections above) and the corrected `docs/TODO_CONSOLIDATED.md`.
- Owner's words of the evening: `logs/e2e_session/OWNER_RECORD_selfplay_evening_20261203.txt` (VM101, git-ignored).

## Owner rulings of the evening, word for word

- 21:04: "#1 yes ,1st thing tomorrow we run run 1. Is everything straightener out and in the repo and on the master todo list? We need a new chat window with  this new task."
  - Read as: run 1 of the three Step 0-6 runs goes first thing 2026-12-04 (runbook `docs/drafts/item7_v1/RUNBOOK_STEP0_6_THREE_RUNS_20261203.md`; he powers the GPU supplies and gives the go; tell him before any GPU run).
- 21:12: "Bayesian for the first run, and wire random in alongside it."
  - Meaning: the first screen comparison uses the Bayesian route in both arms, differing only in objective (hits versus survivor count). The random sampler is wired through the screen path and proved, in parallel with the lane 3 landings, for the continuous selfplay loop. The GPU go for the screen run is NOT given.
- 20:40, of the unlanded selfplay and practice-stream work: "And it needs landed!"

## What the evening established (do not re-derive)

- Selfplay's design already exists in seven-plus records. Start from `docs/drafts/item6_v1/RECONCILIATION_SELFPLAY_20261203.md`. (Project copy `claude/RECONCILIATION_SELFPLAY_20261203.md` is the earlier version without section 12.)
- Owner intent: selfplay is separate, AlphaGo-like, continuous, free range; "Monte Carlo=a large number of random plays"; it reports, walk-forward on back draws is the gate, WATCHER applies.
- Cheap screen and Brief II are ON MAIN (`bd5eb56`, fix `4075a8b`), default off, never run on real draws.
- Lane 3 (LL-12, LL-13, LL-14, CD-17) is on branch `selfplay-nn` `1338194`; practice-stream library on `practice-streams` `f2c3b1e`. Both unlanded.
- Beta X-SELFPLAY-DESIGN: R1 and R2 received and landed. One relay round left on the thread. R2 Q3 is OBJECTION LIVE:
  - the screen refuses `--strategy random` (needs `--derived-anchor-domain`, which is bayesian only; `window_optimizer.py:2059-2085`, verified);
  - a dataset cap at 14454 still admits the item 7 gate's reserved slices (Beta's numbers A `[4402,9428)`, B `[9428,14453)`: UNVERIFIED).
- Beta R2 Q4 dispositions: CD-17, LL-13 (inert), practice library: rebuild on main, after-commit review. LL-12, LL-14: rework first.

## Next task for the new chat

1. Run 1, first thing, when Michael says go.
2. The landing work. Parallel Opus agents, each in its own worktree, each with an attack agent, never committing:
   (a) practice-stream library rebuilt on main as an opt-in tool, truth files outside the learner's workspace;
   (b) CD-17 `record_event` with a write-failure diagnostic, observe-only;
   (c) LL-13 lineage as optional fields, legacy promotion the default;
   (d) the random sampler (`window_optimizer_bayesian.py:1023-1047`, `OptunaRandomSearch`) wired through the screen path and proved (owner 21:12).
   Tell Michael what is launched. Landing by his hand.
3. Then a main integration plan for LL-12 and LL-14 (before-commit class once they count).
4. The dataset boundary for discovery (Beta R1 Q4, R2 Q3): verify Beta's slice numbers against item 7 plan v2/v3, then propose the eligible contiguous prefix to Michael. No discovery play reads real history before this.
5. Read first, not yet read by the lead: `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md`, `docs/DAILY3_CONSUMER_CONTRACT_v1.md:437-453`, `OWNER_RULING_selfplay_contract_not_binding_20261123.txt`, `docs/drafts/grading_v1/PLAN_OUTCOME_KNOWN_LOG_20261129.md:156-162`, `OWNER_RULING_step06_three_runs_20261203.txt`.

## Open with the owner

- Screen: rank as a selection objective; Q3 registry/WATCHER exposure; the GPU go for the first screen run.
- The reserved range / dataset boundary for discovery.
- Lane 3 Q5, Q6; practice Q2-Q5 and item 8's place; learning-loop Q1, Q2, Q7.
- Carried from addendum 7: DeepSeek on/off and the rest.

## Lessons of the evening (owner was angry; keep these)

- Before proposing anything: search the repo AND the project docs AND past chats. Read the repo before using memory.
- A recorded item is a status, not a finding.
- Quote Michael word for word.

## Costs

Agents tonight ran on the subscription route: would-have-cost $2.38 + $3.63 = $6.01. API credits unchanged, $4.00 available.

## Working method notes

VM101 Chrome deviceId `337d9ee9-34bf-4c11-b6a3-c487c96374e1`; terminal `http://127.0.0.1:7681`; reader `http://127.0.0.1:7698/_read/` (restart after a reboot: `(cd ~/tfm_worktrees && nohup python3 -m http.server 7698 --bind 127.0.0.1 > /dev/null 2>&1 &)`). Files go over by quoted heredoc, ASCII only, `set +H` first, sha256 compared. SER8 terminal tab was left open. A scratch clone `/tmp/todochk` on VM101 can be deleted.
