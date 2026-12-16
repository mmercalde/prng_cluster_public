# X-B123-D3 R1 - Alpha review request to Gemini: d3 (B123) s381a text-only change (Step 1 published trial settings)

Written by the lead (Team Alpha), 2026-12-15 (VM101 local time, PST). Gemini is the second reviewer here because Beta's review of the same request (X-B123-SETTINGS R4) was stopped twice by the provider's content filter with no reply (`docs/exchange/LEDGER.md`, R4 rows of 08:51 and 09:05). The owner sent the item to Gemini instead (ruling 2026-12-15 09:02).

## Prior record

**Thread:** round 1 `docs/exchange/to_beta/X-B123-SETTINGS_R1_ALPHA_REVIEW_REQUEST_step1_published_trial_settings.md` and your review `docs/exchange/from_beta/X-B123-SETTINGS_R1_BETA_REVIEW.md` (`docs/exchange/LEDGER.md:139`); round 2 `docs/exchange/to_beta/X-B123-SETTINGS_R2_ALPHA_REPLY_step1_published_trial_settings.md` and your review `docs/exchange/from_beta/X-B123-SETTINGS_R2_BETA_REVIEW.md` (sha256 `89b1b506…8876e08`, `docs/exchange/LEDGER.md:146`): Q1 NO OBJECTION, Q2 NO OBJECTION, **Q3 OBJECTION LIVE** (a lone `skip_min: 51` passes validation and reaches the sieve as `[51, 50]`), Q4 OBJECTION THEORETICAL (L-B). `docs/exchange/DEFERRED.md` holds Q4.

**Round 3 answer:** your R3 review (`docs/exchange/from_beta/X-B123-SETTINGS_R3_BETA_REVIEW.md`, sha256 `1fe8324b…21b18485`) answered NEEDS EVIDENCE on Q1-Q4 because the R3 request listed no searches (`AGENTS.md:60-65`). That was Alpha's omission. The searches are below; the substance, questions and staging folder are unchanged from R3 (request sha256 `352ffc2d…c9df38`). Owner ruling 2026-12-15 08:44 (`logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt`, block "2026-12-15 08:44"): round 4 is a one-time exception, because R3 was refused at intake (no "Searches run" block, `AGENTS.md:60-65`) and reviewed nothing, so it does not count as a substantive round. The three-round cap otherwise stands.

**Searches run** by the lead on 2026-12-15 on main `b1dee15` (the public mirror clone, which matches main), over `docs/` and the git-ignored ruling file:
- S1 `grep -rlE "B123|step1_run_record|records_from_trial|_B123_SKIP_BOUND_MAX|check_skip_bounds" docs/`: 82 session handoffs (`docs/TFM_SESSION_HANDOFF_2026120*`, `_20261210*`; status logs, not opened), and `docs/BETA_FOUR_TRACK_STRATEGY_v1_2_20261209.md`, `docs/BETA_PROGRESS_REVIEW_20261210.md`, `docs/BETA_PROGRESS_REVIEW_2_20261211.md`, `docs/BETA_PROGRESS_REVIEW_3_DISPOSITION_20261211.md`, `docs/PROGRESS_REPORT_FOR_BETA_20261211.md`, `docs/TODO_CONSOLIDATED.md`, `docs/drafts/land10_20261208/LAND10_STAGE.md`, `docs/drafts/one_dataset_b2_20261210/package_s321a.diff`, `docs/drafts/run07_v1/RUN07_SERIES_RESULT_20261213.md`, `docs/drafts/selfplay_u34_20261210/B148_ROW_s348a.md`, `docs/drafts/step5_b94_20261210/DESIGN_Q4_s237a.md`, `docs/drafts/step5_b94_20261210/package_s253a.diff`, this thread's files, `docs/exchange/LEDGER.md`, `docs/exchange/DEFERRED.md`, and the X-WF-GATE-RETRAIN and X-RUN07 exchange files (mentions only).
- S2 `grep -lE "B123|check_skip_bounds|per-checkpoint-folder lock|quick_check"` over `docs/TB_RULING_*`, `docs/PROPOSAL_*`, `docs/CHAPTER_*`, `docs/*_AUDIT.md`, `docs/LEADS.md`, `docs/BACKLOG.md`: no hits.
- S3 `grep -n B123 docs/exchange/DEFERRED.md`: lines 43-44 (your R1 Q6, Q9) and 54 (your R2 Q4, L-B), all THEORETICAL.
- S4 master-list rows on `b1dee15`: B123 (`docs/TODO_CONSOLIDATED.md:353`), B146 (`:376`), B148 (`:378`), B152 (`:380`), B154 (`:382`).
- S5 `grep -nE "16:18|17:13|12:50|08:13|14:53|13:32|B123|d3"` on `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt` (git-ignored, main tree only): the blocks cited in the table below (`:1226`, `:1274`, `:1346`, `:1364`, `:1383`, `:1431`, `:1542`).
- S6 the round records in the staging folder's `docs/drafts/b123_round_20261213/` (READY of s363a-s381a; attacks s369a, s373a, s376a, s380a), read through `READY_s381a.md` and `REATTACK_s380a.md`.
- `docs/PROJECT_FILE_CATALOG.md`: no B123 entry.

**Additional label:** S1's progress reviews and run07 result mention B123 as status; none decides the d3 code. ALREADY RECORDED.

**Documents that decide or record the subject**

| Document | What it settles |
|---|---|
| `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt` (git-ignored; file sha256 `03bc16d0…`) 2026-12-12 08:25 | Fix round for your R2 Q3 (resolve the skip pair with the default before comparing); quoted at `tests/test_step1_b123_published_trial_config.py:2507` |
| same file, 2026-12-14 08:13 (`:1226`) | F1 fix now; F2 a stated limit until d4 (per-checkpoint-folder lock); F3 skip ceiling 2^31-2 in `check_skip_bounds`; L-J accepted |
| same file, 12:50 (`:1274`), 13:32, 14:53 (`:1346`), 15:37, 16:09 | F2 wording; an unreadable stray study alone keeps the retry; a damaged or lost record blocks the retry (any lost record, not only one that could own these rows); marker cost; marker on every new study |
| same file, **16:18** (`:1431`) and **17:13** (`:1542`), quoted verbatim below | d3 scope: accidents in scope, hand edits out of scope as stated limits; scope refined for crashes vs silent corruption |
| `docs/TODO_CONSOLIDATED.md` rows B123, B146, B152, B154 (on main `b1dee15`) | B146 (warm-start pins) and B152 (worker-side cast check) are their own rows outside d3; B154 (`PRAGMA quick_check`) is not in d3 |
| Agent records under `docs/drafts/b123_round_20261213/` in the staging folder: READY of builds s363a, s367a, s370a, s372a, s375a, s379a, s381a; attacks s369a, s373a, s376a (NOT CLEAN), s380a (CLEAN with one condition, closed by s381a's text) | The build and attack history since your R2 |

**Labels:** your R2 Q3 — ALREADY RECORDED (fixed in the 12-12 round; question Q1 below asks you to confirm). R2 Q4 (L-B) — replaced by the F1 lookup work and stated as F2/R2 below. The scope line, F2 and the stated limits — ALREADY RECORDED (owner). Nothing is CHANGES A RULING.

**Not searched:** rig hosts, SER8, the private repository, files outside the repository.

## Owner scope rulings (verbatim, from the ruling file)

> === 2026-12-14 16:18 (owner, verbatim) — d3 scope line: accidents vs hand edits ===
> 1. The test_item4b rerun in both copies and the v3 chain: fine. Carry on.
>
> 2. d3 scope (owner ruling): d3 must hold against accidents (crashes,
>    power loss, storage failures, two processes at once). Hand edits or
>    deletions of checkpoint or study files during a run are out of
>    scope: stated limits, written once in the F1 text, not new rounds.
>    Every future attack brief says this.
>
> 3. Under that ruling:
>    - R3: option (a). A run's own deleted record counts as lost and
>      blocks the retry, same as A2.
>    - R4: stated limits (hand edits to the marker or trial state).
>    - R2: not closed by d4 (the lock stops only live processes; A may be
>      dead). Check whether the checkpoint records which study it
>      belongs to. If yes: a missing or unreadable own study blocks the
>      retry (this is not the "unreadable study on its own" case from
>      13:32; that was a stray study). If no: R2 is a stated limit under
>      point 2.
>    - Route B: put both of your points into the F1 cost text.
>
> 4. Then one build round on the Kamrui (R3, R2 if possible, the text),
>    one re-attack under the new scope, then Beta R2.
>
> 5. d2's b109 note: after the land_defaults parts, as you said.

> === 2026-12-14 17:13 (owner, verbatim) — G1 option (a); scope refined; quick_check row; Kamrui stays on; backup _briefs row ===
> G1: option (a). Widen F2's examples to include a study that reads
> silently wrong after storage corruption, and fix the R2 line in the F1
> text. Refine my 16:18 scope: crashes and power loss mid-write are in
> scope (SQLite's journal covers them); silent corruption of
> already-written data (a failing disk) is a stated limit. Add N1's point
> to cost item (4).
> Separately, a new master-list row: PRAGMA quick_check on studies the
> lookup reads. Measure its cost on VM101's studies first (it caught 5 of
> 5 in s380a); decide on/off after the number. Not in d3.
> Then Beta R2 tomorrow, with a text-only change, no new build round.
>
> Kamrui: stays powered on. No TFM work runs there tonight; start
> nothing there. Never shut down or power off any machine (Kamrui, rigs,
> SER8) without my explicit authorization. Zeus/VM101 only on my go.
>
> State backup gap (_briefs/ not collected): fine for tonight, since SER8
> has the copy. Make it a master-list row so the backup collects
> _briefs/ later.
>
> d7b: send me your comments 1-2 tomorrow.
>
> d7 park: landing it now. Then build the rulings landing and add the G1
> ruling to that paragraph.

## Request

- Owner approval: Michael, 2026-12-15 09:02 PST, "Gemini may review d3 (B123) s381a text-only change."
- **Review class:** BEFORE COMMIT (text of a code package; Gemini positions hold nothing).
- **Base commit:** `b1dee15`. **This review copy is the d3 staging clone** (`/home/michael/tfm_worktrees/d3-beta-r3-20261215`
  on VM101): main `b1dee15` with `docs/drafts/b123_round_20261213/package_s381a.diff` applied (sha256
  `efc500f62691cc118cf5fa027adfe294bab51c10c57008470e0c81deb92fc119`), uncommitted. Read files at their paths in this copy.
- **Under review:** `docs/drafts/b123_round_20261213/TEXT_DELTA_s381a.diff` (the whole change of this round, quoted below),
  `docs/drafts/b123_round_20261213/READY_s381a.md` (section "Text" is the full F1 text after the change), and the docstring
  `tests/test_step1_b123_s370a_round.py:156-163`. The code they describe: `window_optimizer_bayesian.py`,
  `window_optimizer_integration_final.py`, `window_optimizer.py` as in this copy.

## What changed since Beta's round 2 (12-12), in brief

- **Your R2 Q3:** `check_skip_bounds` (`window_optimizer.py:188`) resolves a lone bound against the default before comparing, and refuses above `_B123_SKIP_BOUND_MAX` = 2^31-2 (`window_optimizer.py:1596`); `run_optimization` checks its bounds too (`window_optimizer_bayesian.py:2375`); the `--config-file` route uses the same ceiling (s367a). Tests `tests/test_step1_b123_published_trial_config.py:2507-2523` (your exact case: `{"skip_min": 51}`). Routes outside d3 that reach the GPU loop without this check are rows B146 and B152 (s364a's route list).
- **F1 (the writer's lookup across studies):** before sealing a retry or publishing a trial for recovered rows, the writer reads the studies' run records. Another run's record for the same checkpoint id and row number, a damaged record, or a lost record (a trial at or above its study's records-start mark with no record and no `record_failures` entry, including the writing run's own) blocks the retry; the rows then read `unavailable`. An unreadable stray study on its own keeps the retry (owner 13:32). Key code: `window_optimizer_bayesian.py:771-787` (mark), `:1089-1100`, `:1189-1195`, `:1366-1375`, `:1384`, `:1428`; `window_optimizer_integration_final.py:2066-2099`, `:3861`.
- **This round (s381a) changed text only:** the test docstring `tests/test_step1_b123_s370a_round.py:156-163` and the READY "Text" section. With docstrings removed, all 15 `.py` files parse to the same AST as s379a's (s380a re-attacked s379a's code: CLEAN under the scope line, its one condition being this text).

## The text delta of this round (`TEXT_DELTA_s381a.diff`, sha256 `710d0a5510d885b4f6f9966aef4ccfe509d6a4be585837778643f719252a163b`)

```diff
--- a/tests/test_step1_b123_s370a_round.py
+++ b/tests/test_step1_b123_s370a_round.py
@@ -155,7 +155,12 @@
 
     This is the F2 stated limit (owner 2026-12-14 08:13, wording 12:50): where the clashing run's
     record is not visible to the writer when its lookup reads the studies, no writer check can
-    see the clash. It is closed only by the per-checkpoint-folder lock (d4).
+    see the clash. It is closed only by the per-checkpoint-folder lock (d4). Examples: its study
+    unreadable; the record written after the lookup; or its study damaged by a storage failure so
+    that it reads without error but with the record, the trials or the mark missing (a torn page or
+    a lost journal; s380a G1, owner 2026-12-14 17:13). Crashes and power loss mid-write are covered
+    by SQLite's journal (in scope); silent corruption of already-written data (a failing disk) is
+    a stated limit.
 
     Set-up (s369a P2): s362a's F1 route with a stray unreadable study, and A's record (ck, 2, A)
     hidden from the writer's lookup, as if A wrote it after C's lookup read the studies.
--- a/READY_s379a.md:Text
+++ b/READY_s381a.md:Text
@@ -1,9 +1,11 @@
 ## Text: the new F1 text (scope, stated limits, cost)
 
-> **Scope (owner 2026-12-14 16:18).** d3 must hold against accidents: crashes, power loss, storage failures, and two
-> processes at once. Hand edits or deletions of checkpoint or study files during a run are out of scope. They are the
-> stated limits below, written once here; they do not start new rounds. Where a hand edit leaves a published row with
-> another run's trial, the rows' settings are wrong; d3 does not detect it.
+> **Scope (owner 2026-12-14 16:18, refined 17:13).** d3 must hold against accidents: crashes, power loss, storage
+> failures, and two processes at once. Crashes and power loss mid-write are in scope (SQLite's journal covers them).
+> Silent corruption of already-written data (a failing disk) is a stated limit (F2 below). Hand edits or deletions of
+> checkpoint or study files during a run are out of scope. They are the stated limits below, written once here; they
+> do not start new rounds. Where a hand edit leaves a published row with another run's trial, the rows' settings are
+> wrong; d3 does not detect it.
 >
 > **Stated limits (hand edits and deletions):**
 > - **R4** (s376a): a hand edit that hides a trial from the lookup: its run records **and** the study's
@@ -16,17 +18,23 @@
 >   number names a study, but on the F1 route it names the other run's (B's binding replaced A's while both ran;
 >   measured s379a), so no writer check can see A. With a study unreadable the retry is sealed to B and a later reader
 >   may publish B's trial; with every study readable the writer itself publishes B's trial. Needs F1 (two concurrent
->   resumes of one checkpoint) plus the hand deletion; the concurrent part is closed only by d4, the
->   per-checkpoint-folder lock.
+>   resumes of one checkpoint) plus either a hand deletion (out of scope) or a storage failure that damages A's study
+>   so that it reads without error but without A's record (a torn page or a lost journal; s380a T2, measured with the
+>   same outcomes as the hand removal). The storage route is F2 (below). Both are closed only by d4, the
+>   per-checkpoint-folder lock, which stops the concurrent resume (by reading, not measured).
 > - **L-I** (owner 2026-12-12 13:57 item 5): a partial restore of the checkpoint members with a newer binding folder
 >   leaves the fit check as the only guard.
 > - **L5, L6, L-D, L13-L17** (the hand-edit and forged-record class of
 >   `X-B123-SETTINGS_R2_ALPHA_REPLY_step1_published_trial_settings.md:160`, Q4) are of the same kind.
 > - Records lost by hand after the writer's lookup read the studies are F2 (below), not this list.
 >
-> **F2 (unchanged, owner 12:50):** where the clashing run's record is not visible to the writer when its lookup reads
-> the studies (its study unreadable, or the record written after the lookup), no writer check can see the clash;
-> closed only by the per-checkpoint-folder lock, d4.
+> **F2 (owner 12:50; examples widened 17:13):** where the clashing run's record is not visible to the writer when its
+> lookup reads the studies (its study unreadable; the record written after the lookup; or its study damaged by a
+> storage failure so that it reads without error but with the record, the trials or the mark missing, a torn page or
+> a lost journal, s380a G1), no writer check can see the clash; closed only by the per-checkpoint-folder lock, d4.
+> Crashes and power loss mid-write are covered by SQLite's journal (in scope). Silent corruption of already-written
+> data (a failing disk) is a stated limit; d3 reads such a study as whole. A `PRAGMA quick_check` on read is not in d3
+> (row B154).
 >
 > **F1 cost (s363a + s370a + s375a + s379a).** No retry is sealed, so the rows stay unavailable for good, in these cases:
 > (1) the s326a look-alike route: the rows' own study is unreadable at write time, beside another run's readable record
@@ -41,7 +49,10 @@
 > rows (`_B123Studies._lost_records`, `window_optimizer_bayesian.py:1384`, added to the doubts at `:1428`), so the
 > block is not scoped to records that could own these rows. This includes, by reading and not measured: a
 > record-store failure in any earlier or unrelated run, a trial that ended before its record was stored, a run killed
-> between trial creation and its record store (s376a v10, measured: the trial stays RUNNING without a record), and a
+> between trial creation and its record store (s376a v10, measured: the trial stays RUNNING without a record), a
+> **live run in the same study** (`--resume-study`, another checkpoint) whose trial is in flight, between its start
+> and its record store, at the moment of the writer's lookup: the trial counts as lost and the retry is refused for
+> good although that run stores its record a moment later (s380a N1; s376a v10 measured this trial shape), and a
 > **refused start** (a second run whose study check refuses it leaves a FAIL trial without a record at or above the
 > mark; s376a v14, measured), as well as a hand-deleted record;
 > (5) **the writing run's own trial whose stored record is gone** (no `record_failures` entry accounts for it) beside
@@ -50,7 +61,8 @@
 > Not included: the writing run's own trials whose store failed (accounted for by `run_record_failures`, matched by
 > Optuna number), WAITING trials, and trials before their study's records-from mark.
 > **Route A and Route B** (owner ruling "Route B"):
-> (i) Every Route A run marks its study on its first trial, after the study checks and before its first run record
+> (i) The records-start mark is written on every new study a Route A run creates, and on every study it resumes: every
+> Route A run marks its study on its first trial, after the study checks and before its first run record
 > (`Step1ChunkState.before_trial`, `window_optimizer_integration_final.py:2066-2099`, called at `:3861`;
 > `b123_mark_study`, `window_optimizer_bayesian.py:771-787`). A mark that cannot be stored stops the run before any
 > sieve (`test_s313_lb_a_run_that_cannot_mark_its_study_runs_no_sieve`).
```

## Evidence, with its limits

| Suite (s381a, Kamrui, each lane in its own copy) | Result | Same as s379a |
|---|---|---|
| `tests/test_step1_b123_published_trial_config.py` | 528 passed | yes |
| `tests/test_step1_b123_s359a_round.py` / `s363a` / `s367a` / `s370a` / `s375a` / `s379a` | 67 / 14 / 9 / 6 / 6 / 7 passed | yes |
| `tests/attack_s332a/test_s332a_attack.py` | 25 passed, 1 failed (`test_f5_warm_start_pin_above_int32_reaches_the_sieve` = row B146, outside d3) | yes |
| `tests/test_step1_random_screen.py` (script) | 23 PASS, 1 FAIL `G-DEFAULT-OBJ` = known race, row B120 (`docs/TODO_CONSOLIDATED.md:348`), same with s379a's package | yes |

Limits: these runs were on the Kamrui (CPU only), not VM101. The full fresh-copy proof of d3 on VM101 has **not** run yet; it follows this review. Hit rate is not measured by anything here.

## Scope of this review

The code is unchanged in this round: s381a changed text only (with docstrings removed, all 15 package `.py` files parse to the
same AST as s379a's; every suite count equals READY_s379a's; `READY_s381a.md`, "Proof that only text changed" and "Suites").
**No suite runs are needed, and the attack and probe files (`tests/attack_s332a/`, the `tests/test_step1_b123_*_round.py`
probes) are not needed for this review.** Review the text: `TEXT_DELTA_s381a.diff` (quoted above), the owner's 16:18 and 17:13
scope rulings (quoted above), and the F1/F2 text as it now reads (`READY_s381a.md`, section "Text"), against the code it cites.

## Questions

Allowed answers: `NO OBJECTION` · `OBJECTION` (with `LIVE` or `THEORETICAL`) · `SUGGESTION` · `NEEDS EVIDENCE`. Gemini positions are not binding and hold nothing; the lead verifies each finding at its cited line.

**Q1.** Does the package close your R2 Q3 on every route inside d3 that reaches the sieve (CLI bounds, `--config-file`, `run_optimization` bounds), with B146 and B152 as the recorded routes outside d3? Alpha's position: yes.

**Q2.** Is the F1 lookup correct for the accidents in scope (crashes, power loss mid-write, storage failures that make a study unreadable, two processes at once except F2): does any in-scope route still let the writer seal a retry to, or publish, another run's trial for these rows? Alpha's position: no such route; the last attack (s380a) found none outside F2.

**Q3.** May F2 (as widened in the delta above) land as a stated limit closed only by d4, and the hand-edit limits (R4, the hand route of R2, L-I, L5, L6, L-D, L13-L17) land as stated limits, per the owner's 16:18 and 17:13 rulings? Alpha's position: yes.

**Q4.** Is the F1 cost text (items 1-5 and Route A / Route B, `READY_s381a.md` "Text") accurate and complete — is any case that leaves rows `unavailable` for good missing or misstated? Alpha's position: accurate; items marked "by reading, not measured" are not measured.
