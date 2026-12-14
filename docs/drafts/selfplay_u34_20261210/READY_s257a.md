# READY s257a - persistent workers (U-34 option b): note v2 and the Beta design request

2026-12-11. Worktree at `6ccc4f3`. Documents only: no code, no test run, no commit, no relay, no GPU, no rig. Nothing here
measures hit rate. The two CPU probes are s195a's and were not run again.

## Prior record
Searches, deciding documents, labels and what was not searched: the "Prior record" of `DESIGN_NOTE_U34B_v2.md` and of the request.

## What changed
- The owner's four decisions of 2026-12-11 07:28 are entered as DECIDED: Q7 option B, kernels `per_trial` on the rigs and `keep` on the
  3080 Ti (L-7), 3.4 option A and Q8 option A, and the rig starter in the build order (8.2 step 8).
- The change to the certified rule (fact file `:1883-1884`) is recorded with his words and the reason. The reason is the lead's note
  and is marked as such; his words ask for a reason and do not give one.
- "Name the cause": new section 4.5, gate A17 extended, new gate A22 for the failed commit.
- The request is rewritten: decisions word for word, what changes a certified rule, the 14 answers in one table, seven questions. Five
  are the ones in the brief. Q6 (cancel and reap) is kept because the operating design `:318` puts those bounds in this same exchange;
  Q7 (certified behaviour) is kept from the draft.
- All UNVERIFIED items and M1 to M5 are kept. The full list is in `CHANGES_v1_to_v2.md`.

## Found (by reading, not run)
1. When a commit's delivery fails, the error text is in no record today (COORD:8725-8738, dropped at :10670). Naming that cause needs a
   small coordinator change. It is in the note (4.5, A22).
2. No gate drives the budget restart itself. The note says so; the request (Q1) proposes a gate and asks Beta. I did not add it to the
   note, because the brief allows no other change of substance.
3. The note does not settle which end frame a worker gets when the ledger says `committed` but delivery failed. Asked in Q3. No trial 2
   follows either way.

## Anchors corrected
`agents/watcher_agent.py:3434-3443` to `:3771-3780` (B109). `docs/TODO_CONSOLIDATED.md:236` to `:246` (B37), `:304` to `:314` (B104).
Small v1 slips: Part B `:174-191` to `:175-191` and `:176-178` to `:177-179`; S156 `:134-136` to `:132-134`; PWC `:256-273` to `:258-273`.
The miner, Step 1 and cited test files are the same bytes on `9d17f3a` and `6ccc4f3`; their anchors stand.

## sha256

| File (`docs/drafts/selfplay_u34_20261210/`) | sha256 |
|---|---|
| `DESIGN_NOTE_U34B_v2.md` | `da0c6cb3f49c8b2aa6e89cf4311038c2e6d2c20282ad7fc9c3460747ee84b8d2` |
| `X-U34B-DESIGN_R1_ALPHA_DESIGN_REQUEST_persistent_workers.md` | `2683ca24f3acc50a181ecba5521ea2119017947e5ef329fb53fc0f8a3d8108e2` |
| `CHANGES_v1_to_v2.md` | `8af3c123bfa31398a9961e48ec6516ed839b2625ca21d7ba6f173d2aa0091e0a` |
| `DESIGN_NOTE_U34B_s195a.md` (v1, unchanged) | `89a06ca30005cb0199e750251fc36d44fa458aea4f2c4f56b99276f3dbbc9967` |
| `probe_held_listener_and_quarantine_s195a.py.txt` | `d8533f63fabb809cde07570421fba0412c0eb99500a10c7c65280bde9d774098` |
| `probe_output_s195a.txt` | `686e5f1641b51de584ac586ec7867eacf5aa4e22284ec074969f0f28b28789b0` |

The note's sha256 is inside the request. If the note is edited, the request must be updated.

## What must land with the request
No file of this folder is on main.

1. From this worktree: the six files above and this READY. The request itself goes to `docs/exchange/to_beta/`.
2. **The s180d investigation, NOT on main.** The request lists these three as under review, in this same folder:
   `/home/michael/.local/state/api-agents/worktrees/20261210-071854-s180d/docs/drafts/selfplay_u34_20261210/`

   | File | sha256 |
   |---|---|
   | `PARTB_S7_PWC_INVESTIGATION_s180d.md` | `c59b018975be22cabe4c7f2c5c325d9fb2c7d301b4ab4351eaaf08b2591ca137` |
   | `probe_busy_worker_at_teardown.py.txt` | `bf0ba51061d275c44632c835add20a7534dc562ea94fcf7a4ea17defda282007` |
   | `probe_output.txt` | `0ad5c8f8081a18316d0df519bba86a3d43e4da9407f4454ab9c8fb9790664e61` |

   Land them unchanged. Two of its anchors date from `dcbd478` (`agents/watcher_agent.py:3393`, now `:3730`;
   `docs/TODO_CONSOLIDATED.md:544`). Its sentence "a committed trial has no busy stripe worker" is corrected by the note (3.2).
3. **Recommended: the s103i plan, NOT on main.** The note cites its section B for recorded items:
   `/mnt/scratch/tfm_worktrees/s103i/PLAN_SELFPLAY_OPEN_ITEMS_20261205.md`, sha256
   `5dd5c818da3768a6854f4483b7ebf616e3f0ddb6cf1862a435f40b2559fa8f4c`.

Do not land `X-U34B-DESIGN_R1_ALPHA_DESIGN_REQUEST_persistent_workers.DRAFT.md`. It is s195a's superseded draft, kept here only as copied.

## For the lead
- Order: after the current relay queue (owner, item 4). If main moves before then, check the anchors and the base commit again.
- The ruling file is git-ignored. The budget decision changes a certified rule, so CLAUDE.md section 1 rule 8 asks for a line in a
  tracked document. Row B37 in `docs/TODO_CONSOLIDATED.md` does not have it yet. Landing the note also meets the rule.
- Build order step 7 still says OWNER GO (GPU), as in v1. On 2026-12-11 07:22 the owner wrote "you are authoried to utilie the gpu
  whenever its required". He wrote it about the gate test; whether it covers step 7 is for you or him to say.
- The fact file's section 14 text changes when the code lands, not before.
