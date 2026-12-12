# TFM session handoff 2026-12-03, addendum 6 (18:12 PST): stale-chunk fix reviewed by Beta, ready to land

Read after addendum 5. Where they differ, this file governs. main is still `e67ea98`. Nothing landed by this work yet. No GPU, no rig, no agent running.

## 1. Beta

Owner 17:06: "send the fix to Beta." Thread `X-STEP3-STALE-CHUNK`, R1, on patch v5. Relay verdict REVIEW RECEIVED (428 s).

- Q1, Q2, Q4, Q5, Q7, Q9: NO OBJECTION. Q3, Q6, Q8: SUGGESTION. No objection of any kind.
- Review: `docs/exchange/from_beta/X-STEP3-STALE-CHUNK_R1_BETA_REVIEW.md` (read in full by the lead).
- All three suggestions adopted (wording and records only). Closing note written: `docs/exchange/to_beta/X-STEP3-STALE-CHUNK_R1_ALPHA_CLOSING_NOTE.md`.
- Beta's Finding 2 (runbook hash check lacks `utils/step2_config.py`) was already covered by the runbook edit that lands with the fix.

## 2. What is ready

Landing folder `~/tfm_worktrees/land-step3-fix` (clone at `e67ea98`), 27 paths listed in `~/tfm_inbox/land_step3_fix.paths`. `scripts/todo_landing_check.py` passes.

- Code and tests = patch v6 = v5 + three reworded comment lines in `run_step3_full_scoring.sh` + TODO edits. v6: `/mnt/scratch/s85_combined/step3_stale_chunk_fix_final_v6.patch`, sha256 `1a38a63d145b4f45c7de49094e70fce8e75cd2022ba1bb62593fcf33bd67f4e6`. The three production Python files hash the same as in the tree Beta read.
- Seven suites on v6, finished 18:04, all pass: s81b suite 29/29 + 19/19 mutants; repro 15/15; reach 80/80; s50c 8 passed; e2e step3 selftest 18/18; item 4b 34/34 + 32/32; item 4c 68/68 + 61/61. Logs `/mnt/scratch/s85_combined/logs_v6/`.
- Runbook: s83b's edit (new step P01b rig deploy, P02b lists `utils/step2_config.py`), corrected by the lead: a misquote of the owner removed (two of the lead's sentences sat inside his 11:29 quote, in the runbook and the design note); the "old rig worker fails loudly at argparse" claim replaced (it refuses with exit 1, the retry hides it, work falls back to VM101 one job at a time); line anchors and test counts updated; U-34 marked answered (no).
- TODO: fault row status now "FIX LANDED in this commit ... the rigs do not have it yet"; one new row for the smaller limits (seedless error entries, extra and unreadable result files, the early-exit case N-4).
- Record of all of it: `docs/drafts/item7_v1/READY_STEP3_STALE_CHUNK_LANDING_20261203.md` (in the folder).

## 3. The owner's two commands (in this order)

```
bash ~/tfm_inbox/land_x_step3.sh      # the Beta exchange (docs)
bash ~/tfm_inbox/land_step3_fix.sh    # the fix, tests, runbook, notes
```

After the second one: fill the commit hash into the TODO row that says "this commit" at the next TODO edit.

## 4. After landing, in order

1. Owner powers the rigs, boots them to Proxmox, says so.
2. Lead deploys the landed worker files to the three CTs and verifies by hash (runbook P01b, P02b; owner's 12:22 ruling covers that deploy and its ssh only).
3. Owner's fleet checks; volume gate P10 [GPU, tell the owner first]; survivor-volume one-off if it refuses; owner's go. Run 1.

## 5. Still open

- UNVERIFIED: everything on a real rig; the worker-error retry through real dispatch; no third attack on the last code change; the full walk-forward self-test not run on this tree.
- DeepSeek: owner turned it off at 14:07. Balance showed $21.74 at 17:02 (was $1.74). Not turned back on by the owner; asked 17:44, no answer yet.
- Two chats were open today. Only one session may write in `~/distributed_prng_analysis` at a time, and never during a Beta relay.
- Everything in addendum 3 section 5 and addendum 5 sections 5 and 7 otherwise stands (run 2 thresholds, run 3 needs new launch code, owner choices, scratch not cleaned).
