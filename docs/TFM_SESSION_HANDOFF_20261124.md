# TFM session handoff — 2026-11-24 (Tuesday), written 19:35 PST

Read `claude/TFM_LEARNING_LOOP_OWNER_INTENT_20261124.md` first. It carries the owner's design intent, word for word, and is now also in `CLAUDE.md` ("The learning loop"), `AGENTS.md`, the Project instructions and the fact file (v27.3).

## 0. START HERE next session

Owner, 19:36: the next session starts by finishing item 1. Work the list in this order, one at a time, each landing to both repos with the owner's yes.

1. **Land the walk-forward driver (`e2e-map`) together with the vote harness (`e2e-vote`).**
   - First apply the new grader hash and the landed grader path in `e2e-map` (six places, listed in §5 and in `docs/drafts/e2e_v1/READY_GRADER_DUP_DRAW_20261124.md` on main).
   - `tests/test_step1_screen.py` on main still reads the vote harness from `~/tfm_worktrees/e2e-vote/…`; repoint it to the repo path when the harness lands.
   - Check both branches for gitignored files that hold real work (`*.json`) and for tests that read untracked `data/`.
   - Prove it on a fresh copy of main with ONLY the landing files copied in, suites run one at a time, before asking the owner.
2. The same repeated-draw check in the cheap screen (`utils/step1_screen.py:438-442`). Small.
3. The leads register, one tidy pass (L-8, L-9, L-why-0, L-move-1..3).
4. The three small branches: `pm-record`, `pwc-offset`, and the five leftover notes on `anchor-brief2` (then delete that branch).
5. Then the larger reviews: `ch14-learn`, `ch14-diag`, `selfplay-nn`, `step2-repair` (largest: it changes eight pipeline files). `practice-streams` waits on owner Q2–Q5.
6. Then the wiring that makes the loop turn by itself: Chapter 13 stale-window triggers get a reader (audit B4), selfplay scored by hits and run continuously, walk-forward as the gate.

About a fifth of the 2026-11-23 agent work is landed (2 of 11 branches, plus most of a third).

## 1. State of main

Main is `fe5ac3b` on local, `origin` (private) and `public`. Tree clean. Ten commits landed today on top of `41ad509`, each to both repos:

| Commit | What |
|---|---|
| `f090c69` | `CLAUDE.md` "The learning loop"; selfplay contract owner amendment v1.2; fact file v27.3 (CA procedures PDF is in the repo) |
| `827f4b4` | `AGENTS.md` carries the learning loop for Beta |
| `bd5eb56` | Step 1 window anchor Brief II (`--derived-anchor-domain`, `--anchor-holdout-guard`) and the cheap screen (`--step1-objective screen_hits|screen_rank`, `--screen-config`), all default off |
| `abdf9f7` | WATCHER manifest declares the two Brief II settings (owner hand-landed) |
| `db741b8` | test fix: both window suites compare against `827f4b4` (pre-landing) and refuse a hollow self-comparison |
| `76234eb` | hit-rate grader, `compare_settings`, `switch_check`, tests, records |
| `81c9386` | four `.json` records force-added (owner hand-landed; `.gitignore:41` ignores `*.json`) |
| `b9c5008` | exchange X-E2E-GRADER-LANDED R1 (Beta courtesy review) |
| `bce6407` | grader landing note |
| `fe5ac3b` | grader R26: refuses a dataset with a repeated (date, session). Grader sha256 is now `3ab8ce2a5330fe36ae638e8bf2915e23bdce08bcefc0221eb47e21177fc8f341` (was `c7fe48bf…`) |

Verified today: a fresh Claude Code session and a fresh Codex session on VM101 both answer the learning-loop questions correctly from their loaded instructions; the owner's ChatGPT read the new `AGENTS.md` (blob `f639802e…`) and answered the same.

## 2. Owner rulings and statements today (beyond the intent doc)

- Unreviewed work parks on private branches only briefly; landings go to main on both repos together. Private branches are a short holding area, not a second home (owner concern 16:14; lead's rule).
- Yes to committing today's work to the private branches as a safety save (17:22). Done.
- No second copy of the `data/` run outputs; each data folder's fate is tied to its branch's landing (17:27).
- Landing approvals: documents (16:15), `AGENTS.md` (16:23), Brief II + screen (17:35), test fix and grader (18:32), exchange record and the duplicate-draw fix (18:57, 19:30).
- "lets let beta see it as a courtesy" (18:32): the grader went to Codex after landing, non-blocking.
- 19:36: "everything is documented and you hve already composed the handof- which i hope starts with finishing #1?" — §0 above.
- Earlier in the day: see `logs/e2e_session/OWNER_RULINGS_pending_list_20261124.txt` on VM101 (cheap-screen comparison run yes; run I may pass the 50,000 cap once; selfplay reports, WATCHER applies; person approves each proposed window for now; never drop a model, always a why-report; TODO-WHY-1; Zeus crashes are an undersized PSU; one-off past the cap for the one-card timing test only).

## 3. Measurements today

- **One-card sieve timing at run H's settings** (landed notes `docs/drafts/anchor_v1/READY_ONE_CARD_TIMING_RERUN2_20261124.md`, `…_QUIET_20261124.md`): quiet cores, 2^26 seeds: 79.6 s per window, about 1,085 windows a day; shared cores 153 s. 2^28 extrapolated about 300 s, about 290 a day [UNVERIFIED at 2^28]. The card averaged under 1% use in the big phase; time is processor-side survivor handling, about 75 µs per survivor. Peak card memory 2.5 GiB.
- **Block 0 of the walk-forward on run H** (one 2002 window; one frozen pass, not a measurement of the loop): trained models rank survivors at chance on average. Base, sieve columns on, and train-on-hits all land inside the noise.
- **What moves the training** (ch14-learn `READY_WHAT_MOVES_20261124.md`, 95 runs): the unseeded 80/20 split alone swings pool-300 hits 138 to 174 (SD 13.1). No deliberate change moved the result beyond that. Open leads, not conclusions: fewer Optuna trials / shallower trees a little better (L-move-2); labels from the last 900–1,200 draws a little worse (L-move-1); XGBoost/CatBoost differ CPU vs GPU (L-move-3).
- **The k/1000 line for run H at pool 300 is 153.9 hits over 594 draws**, verified three ways on VM101 (exact counting 153.94; 20,000 simulated pools 153.84, SD 10.56; four different generators incl. OS entropy all about 154). A pool of 300 survivors covers about 259 distinct numbers. Scripts: `logs/e2e_session/verify_random300_20261124.py`, `…_b_20261124.py`.
- **Beta (Codex) courtesy review of the grader:** counting NO OBJECTION (it re-derived run H: 904 pools, expected 17.9, p = 0.19 for 22 hits); development mode NO OBJECTION; refusals OBJECTION LIVE (duplicate draw graded twice) — fixed and landed as R26.

## 4. Lessons recorded today (process)

1. Before landing, run the suites on a fresh copy of main with ONLY the landing files copied in. An agent's worktree has untracked and ignored files a clean tree lacks.
2. `.gitignore:41` ignores `*.json`. A plain `git add` drops them silently; needed ones are force-added (existing practice, commit `d98298c`). Check each branch for ignored files that hold real work.
3. A "default behaviour unchanged" test that takes its baseline from main becomes hollow once the change lands. Pin the baseline to the pre-landing commit and add a non-vacuity check.
4. Run test suites one at a time per worktree; two at once collide on Optuna study files.
5. The dataset files (`daily3*.json`) exist only in the main tree. Suites that need them fail in a bare worktree for that reason alone.
6. The owner's Chrome extension on VM101 can update itself mid-session and freeze the terminal tab; open a new tab to `http://127.0.0.1:7681/`.

## 5. Private branches still parked (origin), and what each needs

| Branch | Head | Next |
|---|---|---|
| `e2e-map` (walk-forward driver) | `953bcf4` | Next landing. Needs the new grader hash and the landed grader path: `docs/drafts/loop_v1/runH_commands/0{0,1,2,3}_*.sh:21`, `scripts/diagnostics/e2e_walk_forward.py:476-477`, `e2e_walk_forward_selftest.py:65` (list in `READY_GRADER_DUP_DRAW_20261124.md`). |
| `e2e-vote` (vote harness) | `3c1f23f` | Land with or before `e2e-map`; `tests/test_step1_screen.py` on main still reads `~/tfm_worktrees/e2e-vote/scripts/diagnostics/e2e_vote_harness.py` (a worktree path). |
| `ch14-learn` | `7368f34` | Landing review; holds the why-report and what-moves notes; proposed leads L-why-0, L-move-1..3 not yet in `docs/LEADS.md`. |
| `step2-repair` | `930fa8b` | Read `READY_STEP2_B3_SWITCH_20261124.md` and Stage 3 body (unread); landing review; Stage 4 (measure) to schedule. Open with owner: C1-Q3, W1, W2. |
| `e2e-grader` | `d52e84b` | Mostly landed. Left out on purpose: `docs/LEADS.md` entry L-9 (numbering vs L-8 draft in `pwc-offset`) and `SWITCH_CHECK_20261123.json` (3.8 MB). Registry repair is a DRAFT under `docs/drafts/loop_v1/registry_repair_20261124/`; the live `parameter_registry.py` is unchanged; the 20 dropped entries and 41 unregistered options need the owner's sign-off as a list. |
| `anchor-brief2` | `280fdfd` | Landed except five timing/prep notes on the branch. Delete the branch after deciding on those notes. Worktree is detached at main. |
| `selfplay-nn` `1338194`, `ch14-diag` `1ba3d6f`, `practice-streams` `f2c3b1e`, `pm-record` `6a09251`, `pwc-offset` `9809d7e` | | Landing reviews. `practice-streams` waits on owner Q2–Q5. |

## 6. Open items

- **Cheap screen has no repeated-draw check of its own** (`utils/step1_screen.py:438-442` loads the dataset itself). Small follow-up, same rule as grader R26.
- **Leads register** (`docs/LEADS.md`): one tidy pass to add L-8 (pwc-offset draft), L-9 (run H pools vs k/1000), L-why-0, L-move-1..3, with consistent numbering.
- **Chapter 13 stale-window triggers have no reader** (audit B4, already recorded). Wiring them is the next piece of the loop after the walk-forward driver lands.
- **Selfplay**: reward by hits on historical draws (via the cheap screen), run continuously, gate by walk-forward. Not built. Runs on real blocks not yet done.
- **Macro view**: 2^26 vs 2^28 per window (lead's pick 2^26, one direct comparison first); the cap question for a many-window run; regime-aware placement using Step 0.
- **Walk-forward as the loop**: let it re-search and retrain as it advances; track when the decay trigger fires and whether hit rate recovers. Every comparison across several split seeds, or the split fixed and recorded (TODO-E2E-21).
- TODO-WHY-1 (automatic why-trigger); NN scaler fix (`scale_guard=value_constant`, E2E-NN-15) not reachable from Step 5; diagnostics agent's real Step 5 run.
- PIECE-MATCHER backup. Rigs are off; run I needs them (cap one-off granted).

## 7. VM101 at close

- Nothing running. Card idle. Six agent windows idle in tmux `tfm` (wf, miss, s2, reg, learn, anc).
- Run outputs on disk only (regenerable, not in git): `~/tfm_worktrees/{e2e-map,ch14-learn,e2e-grader,selfplay-nn,e2e-vote,practice-streams,pwc-offset}/data/`, about 6.5 GB. Worth keeping from `e2e-grader/data/`: `e2e_runH_grade/` and `e2e_runH_grade_followup/` (the counted run H grade and follow-ups).
- Scratch to remove: `~/onecard_{a24,a24r,r24,s24,s26,q26}_20261124` and their `_staging_` folders (detached worktrees from the timing test); `~/tfm_worktrees/grader-dup-draw` and `~/tfm_worktrees/docs-loop` (landed); `~/tfm_worktrees/_review/` (review scratch); dataset copies in `~/tfm_worktrees/anchor-brief2/daily3*.json` (ignored).
- File server on port 7699 (rooted at `~/tfm_worktrees`) is still up; stop it at session end.
- Hardware: Zeus crashes attributed by the owner to an undersized PSU; no card job or heavy VM101 load while he games on VM100. He is close to upgrading the Zeus processor (i9-10980XE under consideration); the sieve is processor-bound, so that helps directly.
