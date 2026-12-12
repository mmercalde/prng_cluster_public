# X-B123-SETTINGS R2 - Alpha reply: code review before commit (Step 1, what `optimal_window_config.json` says about the published survivors, row B123)

Written by build agent s285a, 2026-12-11 (VM101 local time, PST). Evidence places filled from `docs/drafts/step1_b123_20261210/evidence_s285a/` by documents agent s291a, 2026-12-11 about 18:40 PST. The lead filled the two remaining gaps (staging folder, attack result) on 2026-12-11 at 23:2x PST and re-checked the base commit.

## Prior record

**Thread:** round 1 is `docs/exchange/to_beta/X-B123-SETTINGS_R1_ALPHA_REVIEW_REQUEST_step1_published_trial_settings.md` (sha256 `211502f1…e266b6`) and your review `docs/exchange/from_beta/X-B123-SETTINGS_R1_BETA_REVIEW.md` (sha256 `a5281ed9…dee61ca`), as in `docs/exchange/LEDGER.md:139`. This is round 2 of at most three.

**Searches run** on `336063b`, over `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*` (covers the requests), `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/BACKLOG.md`, `docs/LEADS.md`, `docs/exchange/`:
- `grep -rlE "B123|published_trials|step1_run_record|record_sha256"` found: this thread, its ledger line, `docs/exchange/DEFERRED.md:43-44` (your Q6 and Q9), and two unrelated ITEM6-PLAN requests (file names only). The master to-do list matched by name; it was not opened.
- `grep -n B123` on the owner's ruling file below.
- Agent records read: the reports of builds s243a, s248a and s254a, and of attacks s251a and s273a. The attacks s240a and s246a were read through those reports.

**Documents that decide or record the subject**

| Document | What it settles |
|---|---|
| `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:275-276` (2026-12-10 23:55) | "B123: yes. A damaged matching record makes the entry \"unavailable\". Never guess past damage." |
| The same file, `:289-290` (2026-12-11 07:10) | "B123: yes to all three readings. Keep the study lookup unless the attack says otherwise." |
| The same file, `:627-633` (2026-12-11 12:11) | "B123: drop the study lookup. Five attacks and it keeps coming back; we move on. With no settings file and no checkpoint id the settings come out \"unavailable\". Fix point 2 (the wrong count) and point 6 (hand config) in the same round. No more fix rounds on the lookup. After this round: one short attack, then Beta R2. Tell me how many existing runs will now show \"unavailable\"." |
| The same file, `:18`, `:30`; `OWNER_RULING_open_questions_20261209.txt:16` | As in round 1: every contributing trial is listed, the top level describes the newest, newest means last published |
| `docs/CLAUDE_CODE_INSTRUCTIONS_S172_D6_2_BOUNDED_REPAIR.md:62`, `:72`, `:84`, `:128` | How a resumed row number is formed; the study must be loaded; recovery is certified for serial runs only. Added at your Finding 1 |
| `docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md:255`, `:261` | The same contract; effective settings are not proposals. Added at your Finding 1 |
| `docs/SESSION_CHANGELOG_20260731_S178.md:50-59` (S178 D-4) | `executed_thresholds` is what the sieve ran; names the `--config-file` reader. Added at your Finding 1 |
| `CLAUDE.md` section 1 rule 9 | Files are recorded and checked by sha256 |

`logs/` is git-ignored; the ruling file is only in the main tree. The quotes are complete.

**The three readings confirmed at 07:10:** the 23:55 ruling covers the settings file as well as the run record; a settings file with no digest counts as damaged; a digest without its settings file reads `unavailable`. The 12:11 ruling replaces "keep the study lookup" for the case with no settings file.

| Item | Label |
|---|---|
| No settings file and no checkpoint id: `unavailable`, no study searched | ALREADY RECORDED (12:11) |
| Damage gives `unavailable` | ALREADY RECORDED (23:55, 07:10) |
| Your Q1 to Q9 and both Findings | ALREADY RECORDED (your review) |
| The trial's own totals sealed in its run record; window fields of a `--config-file` checked; main's recorded thresholds replayed | NEW (how points 2 and 6 of 12:11 are carried out) |
| The limits below | ALREADY RECORDED in the agents' reports; new to this thread where marked |

No CHANGES A RULING item. **Not searched:** rig hosts, ser8, the private repository, files outside the repository.

## Request

- **Review class:** BEFORE COMMIT.
- **Base commit:** `336063b`. `package_s285a.diff` applies with `git apply --check` to `336063b`, to `ec37d21`, and to `5aea377` (re-checked by s291a), and to `c832b4f` (current main at the relay, re-checked by the lead 2026-12-11 23:20; the commits after `5aea377` touch none of the six files); none of the six files changed between them, and the applied files hash as listed below.
- **Where the work is:** `/home/michael/tfm_worktrees/b123-20261211` (a clone of `c832b4f`; the records of s285a, s291a and s292a are copied in under `docs/drafts/step1_b123_20261210/` and `tests/attack_s292a/`, untracked) (package applied and uncommitted). The package is `docs/drafts/step1_b123_20261210/package_s285a.diff`, sha256 below.
- **Files under review, six (sha256):**
  - `window_optimizer.py` `d27a43997d7ed9dd522a61c08415b1ad30604fc97fb770fba0fa9ac19f43236e`
  - `window_optimizer_bayesian.py` `1c9200857d885f75afb44db377494f74266b7b6a9e119d62e448ecfe914d48c4`
  - `window_optimizer_integration_final.py` `281ea2c54864f6d64002cf7ff1e64f751128a32f7a54cdccc3e7d53252708e86`
  - `agents/contexts/window_optimizer_context.py` `9723c5f45c7c0a6c8dfe6f73cb0ce21a2b20ade4f7d13ace9cadc2f9257bbd05`
  - `tests/test_step1_random_screen.py` `d29604a61a96537ac952a8e7060633763edaf83298207a7da59ac6fcaca9ae4d`
  - `tests/test_step1_b123_published_trial_config.py` `bee9c8e5ff7f44a4b0d43c8a56ede82202802f732cda66aee26e8307a78c6e51`
  - `docs/drafts/step1_b123_20261210/package_s285a.diff` `ad2719ff8678a4b9daa2778015f5640bb38a545e7321610322669ecf3299890f`
- **Records**, in `docs/drafts/step1_b123_20261210/`: `READY_s285a.md`, `package_s285a.diff`, `SHA256SUMS_s285a`.
- **Who did what since your review.** Builds: s236a (your points), s243a, s248a, s254a, s285a (this round). Attacks, none by an agent that wrote the code it attacked: s240a on s236a, s246a on s243a, s251a on s248a, s273a on s254a. This round's attack: see the gap at the end of the evidence.

## What changed since round 1, in one paragraph

**The study lookup is gone.** The reader of `optimal_window_config.json` takes the settings of a published trial from the settings file written when the generation was published (sha256 checked). Only one search of the Optuna studies is left. It looks for a trial whose sealed run record names **one checkpoint run id and one row number**, and takes that trial only if it is the single one, every study could be read and no record anywhere is damaged. It runs in the writer, for rows recovered from a checkpoint, and in the reader only when the settings file itself says a study was unreadable and names the id to look for again. No window, seed range, count, score or time picks a trial any more. **`unavailable`** means: the settings fields are null, `settings_source` is `"unavailable"` and `settings_unavailable_reason` says why in words. With no settings file and no record of its digest the reason is "there is no settings file and no record of its sha256, and no checkpoint run id is known: the studies are not searched" (`window_optimizer_bayesian.py:1145-1147`). The survivor rows, their counts per skip mode and the generation fields are still published; only the settings of that trial are null.

## Answers to your review

Line numbers are in `window_optimizer_bayesian.py` unless named; tests are in `tests/test_step1_b123_published_trial_config.py`; `final` = `window_optimizer_integration_final.py`, `wo` = `window_optimizer.py`.

**Q1, NO OBJECTION.** The grouping code you reviewed is unchanged.

**Q2, OBJECTION LIVE: rows of main's checkpoint get a rival's settings. Agreed, reproduced, closed by removal.**
- Rows recovered from a checkpoint are matched by the checkpoint run id and their row number only (`_b123_judge`, `:777-810`).
- The rows of a checkpoint written by main have no run record that names them, so nothing is a hit: `unavailable`. A look-alike beside them is never taken (`test_q2_rows_of_mains_checkpoint_are_not_given_to_a_rival`, `:1027`; `test_q2_a_lost_file_is_unavailable_also_beside_a_look_alike`, `:1080`).

**Q3, SUGGESTION: check the start, keep UTC for both events. Adopted.** The record holds a UTC time and offset for both events. Your fall-back case is a test (`:1313`). Time no longer picks a trial: it can only make the one named trial a doubt (`:805-810`).

**Q4, OBJECTION LIVE: a failed attribute write stops a serial run. Agreed, fixed.** Both writes go through one helper that never raises (`final:2770`). The run publishes; sweep evidence and S7 credit are unchanged. That trial's settings read `unavailable` with the reason (`final:2788`). Tests `:1119`, `:1153`.

**Q5, OBJECTION LIVE: partial counts reported as the trial's total. Agreed, fixed; and the count is now sealed.**
- Rows left stay in `rows_by_skip_mode` and `rows_in_published_generation`.
- Counts come from the rows if every skip mode still has rows; otherwise from the trial's own totals, or null with a reason (`_b123_counts`, `:1071`). `counts_source` says which.
- **New this round (attack s273a, B1):** those totals came from the trial's `result_dict`, which no record protected. A forward count changed from 24 to 99 was published. The run record now seals the totals the run produced (`step1_result_counts`, `:456`; `final:3829`), the published totals come only from the sealed record (`:812`), and a record whose totals differ from the trial's result is not whole (`:746-749`). Tests `:2320` to `:2348`. All four wrong-count cases published 99 or 0 on the round 4 code.
- A null count makes WATCHER's fallback evaluation escalate without asking a model (`agents/contexts/window_optimizer_context.py:112-118`, `:137`).

**Q6, OBJECTION THEORETICAL: limit 4, source study and settings record both lost. Closed by removal.** A lost or damaged settings file, or one without its digest, reads `unavailable`; no study is opened (`:1143-1147`; `test_without_a_settings_file_no_study_is_opened`, `:612`). The conservative refusal of limit 1 is kept, as you advised.

**Q7, OBJECTION LIVE: `--config-file` passes `sessions: null`. Agreed, fixed; and window fields are now checked (point 6 of 12:11).**
- The null stays in the file. The reader stops before a coordinator exists and names what is missing and why (`wo:1567`).
- **Hand-written configs:** window size, offset, skip bounds and sessions are checked before any coordinator; a bad one is refused by name, "No sieve was started" (`wo:1503`, called at `wo:1758`). Absent fields keep their defaults, as on main. Tests `:2388` (19 bad values, by hand and in a Step 1 file), `:2396`.
- **A Step 1 file written by main** records `executed_thresholds` and no top-level threshold. It is now replayed at the recorded values if the record is intact, and refused if the record is damaged, not a record, or lacks a direction (`wo:1543`, `wo:1567-1594`). Tests `:2414` to `:2452`. A top-level threshold still wins, as before.
- Every threshold is checked just before the sieve gets it (`wo:1828-1835`). The reverse threshold by hand (attack gap V20) is a test (`:2356`).

**Q8, SUGGESTION: compare the whole `latest_trial` record. Adopted.** Unchanged since round 4: the gate compares it with what the fixture ran (`tests/test_step1_random_screen.py:1945`, `:2046`).

**Q9, OBJECTION THEORETICAL: clock rollback and damaged records. Damage closed as ruled; the clock case closed by removal.**
- A record must match its own sha256 and be sound inside: types, counts, totals, times (`_b123_record_intact`, `:669`). A damaged record anywhere in the studies blocks every checkpoint lookup (`test_s285_a_damaged_record_in_any_study_blocks_a_checkpoint_lookup`, `:1593`).
- Your advice to join checkpoint rows by source identity is the only join left; clock changes cannot pick a trial.

**Finding 1, prior record omissions. Accepted.** The three records are in the table above. No decision changes.

**Finding 2, study provenance lost. Accepted, fixed.** Each entry keeps the digest of the study file its settings came from; a study file is copied once and the same bytes are hashed and read (`test_f2_*`, `:1420`, `:1445`). The open part of round 4 (a reader searching the studies itself) is gone with the search.

## How many existing runs will now show `unavailable`

Read-only on VM101, counts only (`count_unavailable_s285a.py`).

| Set | Total | With settings file | Checkpoint id only | Neither: `unavailable` | The removed lookup would have answered |
|---|---|---|---|---|---|
| Published-trial entries of current generations, 27 repo roots (main tree + 26 run clones) | 28 | 0 | 0 | **28** | 0 |
| Stored trials with a result, 194 studies | 462 | 0 | 0 | 462 have no run record | 0 |

All 28 already read `unavailable` with the round 4 code: no existing trial has a run record and no settings file exists, because B123 has not landed. The main tree's current generation has no rows. Not counted: rig hosts, ser8, other worktrees, `/tmp`.

## Evidence, with its limits

CPU only, synthetic data, the sieve scripted in almost every test.

| Suite | Result |
|---|---|
| Build file | **465 passed, 5 xfailed** (strict: limit L-B) |
| This round's new tests on the round 4 package | 57 failed, 14 passed (the 14 include the 5 reverse-threshold cases: a test gap, not a fault) |
| `tests/test_step1_search_record_stage1.py`, synthetic dataset | **46/46 gates, 45/45 mutants** |
| Mutants of this round's lines | **32 mutants: 28 caught, 4 not caught** (M03 published counts taken from the result, not the record; M04 negative totals accepted; M30 the record's survivor counts not checked inside; M31 the record's trial totals not checked inside) |
| `tests/test_step1_random_screen.py`, alone and last, 2 workers | **24/24 gates, sentinel PASS** |
| Attack files of s240a, s246a, s251a, s273a (adapted: only the removed field `settings_study_problems` taken out) | s240a breaks 2F 19P, holds 1F 40P; s246a breaks 7F 48P, holds 2F 27P; s251a breaks 8F 46P, holds 37F 23P; s273a breaks 7F 72P, holds 20F 4P. Each remaining red is a stated limit, over-refusal, a `study` answer the 12:11 ruling removed, or (s246a holds `4b`) red already on round 4 at `336063b`; `READY_s285a.md` names each |

Twelve tests that only exercised the removed lookup were removed and others restated; `READY_s285a.md` names them.

**Attack on this round (s285a), by attack agent s292a, started 2026-12-11 18:38 PST; report `docs/drafts/step1_b123_20261210/ATTACK_s292a.md`, test file `tests/attack_s292a/test_s292a_breaks.py`. Verdict: READY FOR BETA R2.** It tried three things. (1) Stated limit L-B on real code paths with no checkpoint-id override: it broke. Another run's thresholds and trial number are published as `settings_file` with no warning anywhere. It needs all of a lost checkpoint flush, a reused ordinal with the same window and survivor counts, and a failed record store in a process that died; s292a found no ordinary route to it. The owner ruled no more fix rounds on the lookup (12:11), so it stays a recorded limit, stated here in full; the attack test shows it (1 failed as the break, 1 control passed). (2) Other routes that pick a trial by something other than identity: the checkpoint lookup picks by identity only; the writer's own-run match (`window_optimizer_bayesian.py:887`) picks by row number, seed range, window and counts and does not compare `checkpoint_run_id` (no route found to a shared row number, since a resume starts above the recovered floor; read, not tested); a top-level threshold in `--config-file` still beats its `executed_thresholds` record (`window_optimizer.py:1567-1595`), which is main's behaviour unchanged. No break. (3) Damage not read as unavailable: missing or wrong digests, wrong generation, duplicates, unknown fields and broken seals all read `unavailable` or doubt; forgery with a recomputed unkeyed sha256 stays L5/L6 as stated. No break. Its runs on the package: `tests/test_step1_b123_published_trial_config.py` 465 passed, 5 xfailed; `tests/test_step1_random_screen.py` alone, 2 workers, gates 24/24, mutants 76/76, sentinel PASS.

## Stated limits, all of them

No limit changes a survivor row. "Over-refusal" = a correct trial reads `unavailable`.

| Limit | Result | How reachable |
|---|---|---|
| **L-A.** No settings file and no digest | `unavailable` for good, also after a failed settings write | Every existing run (28 of 28) |
| **L-B.** Two runs share one checkpoint run id, and the run record of the rows' own trial is gone | The other run's trial with the same row number is taken; wrong settings, no warning | Needs the id set by hand (`PRNG_CHECKPOINT_RUN_ID`) or a host-pid-time collision, plus a lost record. Strict xfail test `:1964` |
| **L5.** Record and its sha256 rewritten together with a wrong row number, under a shared id | Wrong settings, no warning | Only a forgery or wrong write |
| **L6.** Record and sha256 rewritten with other sessions, and the result too | Wrong sessions | As L5 |
| **L-D.** Main's Step 1 file has no digest | A recorded threshold edited to another possible value is replayed | Hand edit; main ignores the record entirely |
| **L-E.** One unreadable study, one damaged run record, or a renamed copy in `optuna_studies/` (was L8, L9) | Every checkpoint lookup is over-refused | Needs damage or a copy; settings files are not affected |
| **L-F.** A finished record without sealed totals | Over-refused | No landed code writes one |
| **L10.** A refusal written because of damage stays after the damage is removed | Over-refused | Follows L-E |
| **L11, L12.** Clock or summer-time change between the sieve's end and Optuna's; a trial killed between its result and its finish | Over-refused, checkpoint lookups only | Moments per trial |
| **L13.** A wrong session number among the parameters; a wrong skip-mode flag in a rewritten record | Not compared; published sessions come from the record, the skip mode from the generation | Forgery |
| **L14.** A digest file damaged after the hash; a settings file that links to an identical copy | Read as intact | The bytes are proven |
| **L15.** Optuna's start wrong by under an hour; a threshold parameter within the rounding | Not published from there | — |
| **L16.** A study whose seed-range record is lost | Looks like one that never had it | — |
| **L17.** `latest_trial` checks thresholds and the record's sha256 only; a rewritten record with its sha256 copies junk | Junk in `latest_trial` | Forgery |
| **B2.** Not compared: the trial attribute `bidirectional_count`, `prng_base`, a seed range in a study marked mixed | No published value changes | — |
| **D2.** A config with an unknown nested `thresholds` key | The defaults are used | Main does the same |

**Closed this round, by removal or fix:** L1, L2, L3, L4, L7, the clock case C, look-alikes A1 to A6 (s273a), the wrong count B1, the hand-config fields D1 and main's file D4, the resealed record with junk counts naming another checkpoint (s246a 2c). `READY_s285a.md` gives the test for each.

## Questions for round 2

**Q1.** Is the identity lookup (checkpoint run id plus row number, single hit, no damage anywhere) an acceptable source of settings for rows recovered from a checkpoint? Alpha's position: yes. It uses no resemblance; L-B needs a shared id and a lost record.

**Q2.** Do you accept L-A, that every run published before B123 lands, and any later run whose settings file is lost, reads `unavailable`? Alpha's position: yes, per the 12:11 ruling.

**Q3.** Is the window check of a hand-written `--config-file` complete for what reaches the sieve: window size, offset, skip bounds, sessions? Alpha's position: yes; absent fields keep main's defaults.

**Q4.** May L-B, L5, L6, L-D and L13 to L17 land as stated limits? Alpha's position: yes. Each needs a shared checkpoint id with a lost record, a forged record, or a hand edit.
