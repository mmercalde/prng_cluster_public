# X-M1-ITEM8A R1 - Alpha review request to Gemini: the 2-hourly state backup waits while a draw is unreleased (M1 item 8 part A, rows B139 and C18)

Written by the TFM lead (Claude, Team Alpha), 2026-12-24. The lead wrote none of the code. Codex built it (cx-lx08, on its own cx-lt08); a Claude agent that wrote none of it attacked cx-lt08 (l153a). Gemini has not seen it before.

## Prior record

**Searches run**, 2026-12-24, main `63c72d7`. "The record set" is `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (also covers the requests), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/`.

- `git grep -lE 'tfm_state_backup|state backup'` over the record set: `docs/TODO_CONSOLIDATED.md`; the item 7 lane 1 thread, `X-6P2-SCRAPER_R2`, `X-U2-DRAW-SOURCE_R1`, `X-U4-SCRAPER_R1` in `docs/exchange/` (read as names).
- `git grep -nE '^\| *(B139|C18) '`: rows B139 (`docs/TODO_CONSOLIDATED.md:470`) and C18 (`:586`).
- `git grep -lE 'ITEM8|lx08|lt08|l153a' HEAD -- docs`: none. No earlier request or review of this package is on main.
- The builder's and the attacker's own prior records open `READY_lx08.md` and `ATTACK_l153a.md`.

| Item | Label |
|---|---|
| An unreleased draw must not leave VM101 in the backup | ALREADY RECORDED (B139) |
| The whole backup waits instead of leaving files out | CHANGES A RULING (B139, 2026-12-11), by the owner himself, 2026-12-24 6:51 PM, quoted below |
| The backup itself, every 2 hours, two copies | ALREADY RECORDED (C18) |
| l153a's BREAK 2, GAP 7, NIT 4 | ALREADY RECORDED (`ATTACK_l153a.md`); what became of each, below |
| The follow-up notice comes once, not every 24 hours | NEW, seen by the lead while writing this; Q4 |

**Not searched:** the installed script on VM101 and its settings, its timer, the private repository, SER8, the Kamrui.

## Request

- Owner approval: Michael, 2026-12-23 10:31 AM, "yes to both- after sending post the m1 list"
- (a) That was his yes to: "Let Codex build Beta-class items too, with a different reviewer. A Claude agent attacks the code, and Gemini reviews it in Beta's place." It named two other items (25 and 52), **not this one**. The route stands for all Codex-built code in the workflow v1.4a that he approved the same day (`docs/TEAM_BETA_ALPHA_WORKFLOW_LAYOUT_v1_4a_20261223.md:192`). The advisor, not the owner, named item 8 part A for it.
- (b) **The requirement, his words of 2026-12-24, 6:51 PM:** "Yes. Approve temporary backup deferral while an unreleased draw exists. This supersedes the December 11 and December 21 backup requirements to the extent necessary for this change. Requirements: Preserve the last successful backup. Defer when a draw is pending or its release status cannot be determined. Use existing synchronization mechanisms to prevent an unreleased draw from entering the backup during collection. Resume normal backups following release. Notify me if backup deferral becomes prolonged. [...] Reuse existing functionality. No new backup architecture, file-search mechanism or extensive development project. Implement the smallest reliable solution and move on."
- (c) **The frame** is the owner's permanent directive (`CLAUDE.md`, top): functionality first, proportionate testing, no scope creep. Please look for what would let a draw out, stop the backup for good, or lose a good backup. Not for every thinkable failure.
- **Review class:** BEFORE the hand landing. Your review is not binding and holds nothing; the lead checks each finding at its lines.

### What it does

1. Before it collects, the backup takes the stage's own lock, `predictions/stage_release.lock` (`acquire_stage_lock`, `tfm_state_backup.sh:256`), and asks the project's own `candidate_status` in a small child process (`STAGE_STATUS_CODE` `:277`, `stage_status` `:328`).
2. A pending draw, a stage that broke off, an unreadable pointer or record, no answer in 5 seconds, or a lock not free after 2 seconds: the run ends as `deferred` (`defer`, `:370`), exit 0; no copy is touched and no old one is removed.
3. Otherwise it collects while it holds the lock, lets go, and only then sends (`:1141-1156`).
4. With no lock file (VM101 today: no stage has ever run there) only the candidate pointer counts before collecting; after the last read it looks again for the candidate or the lock and throws the new collection away if one appeared.
5. The first notice comes 6 hours after the first deferred run, one more 24 hours later. The first good backup after a wait says `resumed`.

### Files

Base: main's head when the copy is made. All in `docs/drafts/m1_item8a_defer3_20261224/` of the copy, but for the test.

| File | What |
|---|---|
| `tfm_state_backup.diff` | **The diff under review**, against the installed script with its private host lines masked (`192.0.2.10` is a made-up address) |
| `tfm_state_backup.sh` | The whole script after the diff; line numbers here are of this file |
| `tests/test_state_backup_defer.py` | 16 tests |
| `READY_lx08.md`, `delta_since_lt08.diff`, `ATTACK_l153a.md` | The builder's report, what changed after the attack, the attack |
| `scripts/stage_release.py`, `pool_contract.py` | On main, unchanged: the lock, `candidate_status`, the order in which a stage writes |

The script lies outside the repository (`~/bin/`). The owner installs it by hand from the diff, the old file kept with its sum (`READY_lx08.md`, "READY").

## The attack (l153a, on cx-lt08) and what became of it

- **B1** (one dry run of the scraper made the backup wait without an end): **fixed** by the narrower rule that the attacker tried. The fetched pages and the known-outcome log never enter a copy: `predictions/` and `data/` give only a file count and a size (`:856`).
- **B2** (installing the whole file would install the made-up address): **fixed**; the install takes the diff.
- **G1** (a version file that no record explains is copied): two of three states now wait; the third, a stage killed before the candidate and then the whole `predictions/` folder deleted, is **a stated limit**.
- **G2** (age counted from the last good backup): **fixed**, from the first deferred run. **G3** (notice every 24 hours): **changed** to one follow-up; see Q4. **G4** (shutdown limits changed): **taken back**. **G5** (a stage waits while the backup collects, no message): **stated**. **G6** (12 planted faults not caught): eight now caught by run; the rest are harmless by l153a's own table. **G7**: **labelled**.
- What held: in 57 tries with a stage killed or begun at every point no draw got into a copy; on a machine like today's VM101 the new script did exactly what the installed one does, in 13 steps.

## Proof

The builder's: 16 tests green, red on cx-lt08; 12 kill points and 30 race points with no leak; both copies byte for byte unchanged after each wait checked. Made-up folders and stand-ins for ssh, rsync, git and the notice; no real backup, no real draw, not on VM101. No test was run on this copy.

## Questions

Allowed answers: `NO OBJECTION`, `OBJECTION` (with `LIVE` or `THEORETICAL`), `SUGGESTION`, `NEEDS EVIDENCE`. Please give a `file:line` for each claim about the code.

**Q1. Can an unreleased draw still get into a copy?** `tfm_state_backup.sh:256-275`, `:277-341`, `:396-419`, `:1141-1156`; the order in which a stage writes, `scripts/stage_release.py` (`do_stage`).

**Q2. Can the backup wait for ever after a draw has been released, or on an ordinary VM101 with no draw waiting?** The strict reading of the two ledgers in `:277-326` (a record of a kind it does not know ends as `status-unavailable`): does main write any record into `predictions/outcome_known.jsonl` or the release ledger that this refuses?

**Q3. Can a deferred or thrown-away run harm the last good backup, the ledger stamp or the caches?** `defer` `:370-394`; `copy_ledger` `:1031`; `:1141-1162`.

**Q4. The notice.** His requirement is "Notify me if backup deferral becomes prolonged". The code sends at 6 hours and once more 24 hours later, then never again until a good backup (`:375-377`). The lead thinks it should repeat every 24 hours for as long as it waits (one condition). Is there any reason against it, and is anything else wrong in `defer_history` (`:343-368`)?
