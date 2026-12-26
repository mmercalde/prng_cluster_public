# X-M2-PLAYONCE R1 - Alpha review request to Gemini: one selfplay episode from made-up draws, with the existing commands (M2, row B41, first piece)

Written by the TFM lead (Claude, Team Alpha), 2026-12-24. The lead wrote none of the code. Codex built it (cx-lw41, on its own cx-lt41); a Claude agent that wrote none of it attacked cx-lt41 (l154a). Gemini has not seen it before.

## Prior record

**Searches run**, 2026-12-24. "The record set" is `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (also covers the requests), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/`.

- By the builder: `rg -n -i 'range.miner.*(selfplay|episode)|\bB41\b|play_once|practice episode'` over the record set, 26 lines (`READY_lw41.md`, first section).
- By the attacker: `play_once|dev/shm/prng|ramdisk` over the record set, rows B40 and B41, the operating design (`ATTACK_l154a.md`, first section).
- By the lead: row B41 (`docs/TODO_CONSOLIDATED.md:371`) and `docs/exchange/from_beta/X-SELFPLAY-ENGINE_R1_BETA_REVIEW.md`, as that row sums it up: one engine, no clone, NO OBJECTION; idle time, OBJECTION LIVE (a draw that arrives just after a selfplay trial starts makes the foreground cycle wait).

| Item | Label |
|---|---|
| Selfplay runs when TFM is idle, on RANGE-MINER, and only reports | ALREADY RECORDED (B41; `docs/TFM_SELFPLAY_CURRENT_OPERATING_DESIGN_v1_0.md`) |
| Beta's idle-time objection | ALREADY RECORDED; **open, not solved here**: this piece is started by a person with TFM idle |
| The runner `scripts/practice/play_once.py` | NEW to review |
| l154a's BREAK 4, GAP 6, NIT 3 | ALREADY RECORDED (`ATTACK_l154a.md`); what became of each, below |
| Anything that changes a ruling | none |

**Not searched:** the owner's ruling files in `logs/`, VM101 outside the repository, SER8, the private repository.

## Request

- Owner approval: Michael, 2026-12-23 10:31 AM, "yes to both- after sending post the m1 list"
- (a) That was his yes to: "Let Codex build Beta-class items too, with a different reviewer. A Claude agent attacks the code, and Gemini reviews it in Beta's place." It named two other items (25 and 52), **not this one**. The route stands for all Codex-built code in the workflow v1.4a that he approved the same day (`docs/TEAM_BETA_ALPHA_WORKFLOW_LAYOUT_v1_4a_20261223.md:192`). The advisor, not the owner, named this package for it.
- (b) **The frame** is the owner's permanent directive (`CLAUDE.md`, top): connect what exists, build only what is missing, no scope creep. M2 is "unattended experimental learning"; this is its first piece, one play by one command, not yet by itself.
- **Review class:** BEFORE COMMIT. Not binding, holds nothing; the lead checks each finding at its lines. It lands behind item 54 (the practice loop), whose change to `step23_endpoints.py` it needs for Steps 2 and 3 on one machine; that change is not in this copy.

### What it does

`scripts/practice/play_once.py FOLDER --commit HEAD` makes one new folder and calls the existing programs in it, one after the other: a clone of the repository, made-up draws (`scripts/practice/practice_streams.py`), Step 1 with RANGE-MINER on this machine's own card, Step 2, Step 3, and one selfplay episode (`selfplay_orchestrator.py --single-episode`). Each step writes one row to `report.jsonl`: command, times, exit code, sha256 of what it read and wrote. It refuses to start while another TFM program runs. A stop (Ctrl+C, a closed window, a kill by SIGTERM) ends the step and the worker, so that the card is free.

### Files, in the copy

| File | What |
|---|---|
| `docs/drafts/m2_play_once3_20261224/package_lw41.diff` | **The diff under review**, two new files, applied in the copy |
| `scripts/practice/play_once.py` | The runner, 317 lines; line numbers here are of this file |
| `tests/test_play_once.py` | 55 tests, with stand-in programs |
| `docs/drafts/m2_play_once3_20261224/READY_lw41.md`, `delta_since_lt41.diff`, `ATTACK_l154a.md` | The builder's report, what changed after the attack, the attack |

## The attack (l154a, on cx-lt41) and what became of it

- **BREAK 1** (`optuna_studies/` missing in a fresh checkout, Step 1 stops): **fixed**, the runner makes it.
- **BREAK 2** (no second play without handwork, old copies in `/dev/shm/prng`): **fixed** by taking out: the pipeline's own preload clears and checks them.
- **BREAK 3** (a closed window left Step 1 and the worker on the card): **fixed**, SIGHUP is handled unless `nohup` ignores it.
- **BREAK 4** (its own starter refused it) and **GAP 1** (found by mistake, missed): **fixed**, it reads the programs' own argument lists. A WATCHER that lives and waits still counts as active; the caller that starts plays from WATCHER is the next piece.
- **GAP 2** (exit 0 without output): **fixed**, a missing required file fails the step. **GAP 3** (what the next play can learn): the rows point to the files by hash; more is a later piece. **GAP 4** (more than one trial cannot work): **refused** now. **GAP 5** (the 180 s to the listening are not measured on VM101): **stated**. **GAP 6** (14 of 22 planted faults not caught): ten new ones for this round, all caught.

## Proof

The builder's: 54 passed, 1 skipped; 55 with item 54's file; red on cx-lt41. Stand-in programs only. **No real play has run**, and no test was run on this copy.

## Questions

Allowed answers: `NO OBJECTION`, `OBJECTION` (with `LIVE` or `THEORETICAL`), `SUGGESTION`, `NEEDS EVIDENCE`. Please give a `file:line` for each claim about the code.

**Q1. Would the first real play run through?** Check each command that `main()` builds against the options and files the called program really takes and writes on this base: `practice_streams.py`, `window_optimizer.py`, `miner/range_miner_worker.py`, `run_scorer_meta_optimizer.sh`, `run_step3_full_scoring.sh`, `selfplay_orchestrator.py`. The required files of each step are its `writes` list.

**Q2. Can a play touch anything of the real TFM?** The real dataset, pointer, ledgers, studies, coverage records, models, predictions, or a rig; also through a fixed path in a called program, given the clean environment and the clone.

**Q3. Is the card always handed back?** `stop`, `wait_for_step1`, the `finally` of `run`, the signal handlers.

**Q4. Can the look for another run (`is_tfm_run`, `other_tfm_run`) miss a real TFM program that uses the card or `/dev/shm/prng`?**

Nothing here measures hit rate, and nothing here is a claim about it.
