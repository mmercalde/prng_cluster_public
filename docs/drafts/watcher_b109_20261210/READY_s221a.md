# READY s221a: B109 package description and Beta request, round 1 (2026-12-10, base 3f1d274)

## Prior record

The searches, governing documents, labels and what was not searched are at the top of `PACKAGE_s221a.md` and of the request. They are not repeated here.

## State

**Both documents are written. The request cannot be sent yet: the lead has two places to fill in.** I changed no code, ran no test, and committed, pushed or launched nothing. Nothing here measures hit rate.

I applied s216a's 33 files to this worktree. All are byte-equal to the source, and the hashes in `READY_s216a.md` match.

## Before sending

1. **Stage the package** at `/home/michael/tfm_worktrees/b109-20261210`. The folder did not exist when I looked. It needs this whole draft folder as well as the four changed files. Then remove the `[LEAD: ...]` note in the request, section "Request".
2. **Fill in the section "Sixth attack"** with s220a's result. If s220a leads to a code change, the hashes, line numbers and test counts in both documents must be checked again.

Filling in the request changes its hash below.

## Paths the request tells Beta to read

**In the staging folder**
- `agents/watcher_agent.py`
- `utils/step1_search_ledger.py`
- `watcher_policies.json`
- `tests/test_watcher_b109_loopback.py`
- `chapter_13_triggers.py` (`:717-725`, unchanged file)
- In `docs/drafts/watcher_b109_20261210/`: `PACKAGE_s221a.md`, `READY_s216a.md`, `watcher_agent_s216a.diff`, `ATTACK_s182a.md`, `ATTACK2_s187c.md`, `ATTACK3_s192a.md`, `ATTACK4_s197a.md`, `ATTACK5_s211a.md`
- Through `PACKAGE_s221a.md` also: `READY_s180c.md`, `READY_s184b.md`, `READY_s193a.md`, `READY_s204a.md`, and `meta_prediction_optimizer_anti_overfit.py` (`:464`, unchanged file)

**In the main tree**
- `CLAUDE.md` (learning loop, item 5; section 1 rule 3)
- `docs/TODO_CONSOLIDATED.md` (rows B94, B109, B129)
- `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md` (`:54`, `:220-235`, `:384`)
- `docs/exchange/to_beta/X-R22-FINALFIT_R3_ALPHA_REPLY.md` (`:7`)
- The X-B94-COMPARE R1 request and review in `docs/exchange/`
- In `logs/e2e_session/`: `OWNER_RULING_four_track_lanes_20261209.txt`, `OWNER_RULING_run3_decisions_b109_high_20261207.txt`, `OWNER_RULING_owner_questions_batch2_20261207.txt`, `OWNER_RULING_lead_list_20261208.txt`

## What I was unsure of

1. **N = 3 for B109.** The brief lists it as an owner ruling. In the ruling file, `:42` gives 3 for self-started retrains (B129). `:194-199` confirms a limit N for B109 but names no number. The request says exactly this.
2. **"Their own limit N inside a run"** (`:195-196`). The build counts per chain of searches, also across restarts. That is stricter than per run. I found no owner line that names the chain rule.
3. **"Earlier breaks 4 to 6"** are breaks 4, 5 and 6 of the **third** attack. `ATTACK4_s197a.md` section 8 marks them as required.
4. **The 29 tests do not cover everything open.** One example: after a lost decision log, a valid loop-back is refused (`ATTACK2_s187c.md`, BREAK 5). Its old tests are out of date, so the break is open without a valid red test. These items are in `PACKAGE_s221a.md`, table 5 C.
5. **A closed terminal still writes the halt file** and so stops other WATCHERs. Round 5 corrected the text only. This is by reading, not run.
6. **The `watcher_agent.py` command's own exit code** is in neither switch-off comparison, and round 5 changed those lines. By reading they are safe. The request asks about it in Q1.
7. **Two replaced tests** still need the lead's yes (`READY_s216a.md`, "For the lead"). The request says twelve tests are out of date, which includes both.
8. **Severity of switch-on defects.** Under Beta's rules these are probably THEORETICAL, because the switch ships off. The request asks Beta to say which kind each objection is and whether it must be closed before the switch goes on.
9. **The test logs are git-ignored,** so a clone does not hold them. They are in s216a's work folder, under `logs/s216a/`.
10. **Step 5's exit code 3 is not in the latest B94 report I found either.** `READY_s214a.md:95` (work folder `20261210-181020-s214a`) lists it under "Left open". I did not look for a later round.
11. I did not check whether the third attack's surviving mutants are caught by now.

## Files (sha256)

| File | sha256 |
|---|---|
| `docs/drafts/watcher_b109_20261210/PACKAGE_s221a.md` | `aee8a6ed32934ec352268075da39b19d09a30837873d5acf4ec8f255b2461967` |
| `docs/exchange/to_beta/X-B109-LIMITS_R1_ALPHA_REVIEW_REQUEST_watcher_loopback_limits.md` | `352fe4fc2faaa48712ffe6b152767d03663328a3602701f1274f85ac9438c312` |
| `agents/watcher_agent.py` | `ae56091b46639a60d59ed7ae10d93280202f30cdb1bf04d09ebce08124d01eb6` |
| `utils/step1_search_ledger.py` | `ccf50bd56aeacc4652ffc52407b1913b946158a892d397f5b089b37115f2d4b7` |
| `watcher_policies.json` | `55925c6d3f38cd0ea9b3f9ba65da22bfd176f74983685ce3d37ddadeb803cc72` |
| `tests/test_watcher_b109_loopback.py` | `d9cf81af1ac2a6c60c7862ca97f4e8b646b66992cdf9a28460f46c45cf33360e` |
| Owner ruling file as read (227 lines, main tree) | `20c93e2c49c1bb71c7705876170e2579c81e6bd0e38a81a41f3593dbbce649f2` |

The other 29 files of the package are in `PACKAGE_s221a.md` section 6.
