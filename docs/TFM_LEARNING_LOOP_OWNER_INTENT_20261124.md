# TFM — the learning loop, as the owner intends it (2026-11-24)

**Read this first in any new session.** It records Michael's design intent for TFM as a whole, in his words, and where each link of the loop stands. Written by Team Alpha (lead) on 2026-11-24 from the day's conversation. Michael: "your current understanding of the TFM is what we need to push".

Status of this document: a project note. Nothing here is landed in the repository. Repository changes it implies are listed in §5 and wait on the owner's yes.

## 1. The owner's statements, word for word (2026-11-24, Pacific time)

- 14:58 — "Interesting results from the noise floor. I have two take aways..#1 this data was designed to \"look\" like noise. But we know it's from a prng.  #2 we determined early on that due to dual prng's and two algorithms there would be a regime change in the data ( it's in the repo) so your take away\"every comparison from here on has to be run across\" fits that premise"
- ~15:10 — "serch again- thepublic ca lottery documents are in the repo- the regime change im speaking of are step 1-2 or 3 option of running a new window search"
- 15:31 — "To be honest(and you know this) the code is designed to run autonomosly. As new draws arrive step 1 -6 perorm their extractiona and learing- in a loop - its supposed to get better- we arent looking for 100% remember"
- 15:32 — "\"The design is a loop that reruns as draws arrive and keeps what works.\" AND if what was working is no longer working- regime change"
- 15:34 — "also - may i point out that self play WAS designed to be seperate- and it was actually supposed to perform kil alpha -one(befrore i new what alpha -on was). I expected to to run continuosly"
- 15:37 — "there was an old microsoft engineer (has a youtube channel ) and he train a ml to play the video game tempest. while i realize that his method was different than our application it nonetheless got me thinking that \"why couldnt we just let an ml run through plays finding these widdows of opportunity\""
- 15:46 — "i understand your gate quesiotn regargding chapter 13 but  i recall that self-play or walk forward was that gate or test on backdraws and thats the reason or way we would judge to use what self play discovered- does that make sense.  regarding the \"timing test\" yes if cores are good we can allocate more - also im very close to upgrading the zeus processor"
- 15:47 — "YES- thats the learning loop- and couple all that with our ml trees and NN and we have a learing system"
- 15:48 — "dont foreget chapter 14"
- 15:48 — "ok- your current understanding of the TFM is what we need to push- will you remember that or do we need to update the documenation?"

Earlier the same day (recorded in `logs/e2e_session/OWNER_RULINGS_pending_list_20261124.txt` on VM101): selfplay is the sandbox that reports and WATCHER (fed by ML/NN) applies; never drop a model for poor health, always explain why; the automatic why-trigger must not be forgotten (TODO-WHY-1).

## 2. The loop in plain words

TFM is a learning system that runs on its own. The target is an edge over `k/1000` on draws the sieve never saw. It is not 100%.

1. **Sieve (Step 1, with Step 0 regime context).** Brute-forces seeds against a window of draws, both directions, and keeps the survivors.
2. **Scoring and features (Steps 2–3).** Heuristic extraction from the survivors.
3. **Trees and the NN (Steps 4–5).** Learn which survivors to trust. Four families are kept. None is dropped for poor health; each poor result gets a why-report.
4. **Pools (Step 6).** Survivors vote into prediction pools.
5. **Chapter 13 (live feedback).** Grades each new draw. Fast loop: relearn on the current survivors. Slow loop: when what was working stops working, that is the regime change, and the answer is a new window search (Steps 1–3).
6. **Chapter 14 (diagnostics).** Watches the training itself and says why a model is or is not learning. Its findings inform selfplay and WATCHER. The NN is the model that can be looked inside.
7. **Selfplay.** Separate from the main code. Runs continuously, replaying history to find windows of opportunity and better settings (the owner's Tempest idea; the AlphaZero idea before he had the name). It reports; it does not change the main code.
8. **Walk-forward on back draws = the gate.** What selfplay finds is judged by replaying it on historical draws selfplay did not score itself on, against the current settings.
9. **WATCHER.** Applies what passes the gate. A person approves each change for now; automatic within limits later (ruling 4b, 2026-11-24).

Why regime change is expected, per the record: the CA draw procedures (`docs/reference/CA_DAILY_SLP_DRAW_PROCEDURES_20210609.pdf`, in the repo) describe an RNG program that selects primary and alternate draw machines and two RNGs, A and B (§V.4, §XVI.3); see `CLAUDE_CODE_REPORT_ATTACK_PLAN_FROM_PROCEDURES.md` §A.4 and `CLAUDE_CODE_REPORT_SIEVE_CONTINUITY_MODEL.md:205-220`.

## 3. Where each link stands (2026-11-24)

| Link | Status |
|---|---|
| Steps 1–6 run end to end | Landed. Step 2's output changes nothing downstream today (step2-repair branch drafts address this). |
| Window search on one card | Works on main (execution set `localhost`, 1 card, proven 2026-11-24). |
| Window anywhere in the ~14,000 draws (Brief II) | On private branch `anchor-brief2`, not landed. Main places windows at positions 0–100 only. |
| Cheap screen (score a window by hits on the draws after it) | On `anchor-brief2`, not landed. |
| Stale-window / regime-change triggers (Chapter 13 §10.4) | Numbers computed; no reader acts on them. ALREADY RECORDED as audit item B4. To wire. |
| Chapter 14 diagnostics and why-reports | Branches `ch14-diag`, `ch14-learn`; used by hand on block 0 today. Automatic trigger owed (TODO-WHY-1). |
| Selfplay | Branch `selfplay-nn`; ran on practice streams only. Not continuous, not yet on real blocks. Reward by hits on historical draws: proposed by the lead, not built. |
| Walk-forward driver | Worktree `e2e-map`; first real block and two variants ran 2026-11-24 with leak checks passing. Not yet used as a gate; not yet looping re-search and retrain. |
| Route for selfplay/ML to hand WATCHER a proposal | Designed (rulings 4a/4b), not landed. |

## 4. Measurements that bear on the loop (2026-11-24)

- Block 0, one 2002 window graded from 2006 on: trained models rank survivors at chance on average; split-seed noise is SD ≈ 13 hits at pool 300, so every comparison must be run across several split seeds. This is one frozen pass, not the loop.
- The training target `holdout_quality` does not track hits (rank correlation −0.002 with label-block hit counts). 37 of 89 training inputs were constant in the one-trial run.
- One-card sieve timing at run H's settings (anchor-brief2 `READY_ONE_CARD_TIMING_RERUN2_20261124.md`): 52 s per window at 2^24 (≈1,660 a day), 153 s at 2^26 (≈560 a day), ≈560 s at 2^28 by extrapolation [UNVERIFIED at 2^28] (≈155 a day). Upper bounds: cores were shared. The card averaged 4–5% use; time goes to processor-side survivor handling (≈160 µs per survivor). Peak card memory ≈2.5 GiB.

Measurement that settles whether the loop works: a walk-forward in which the loop re-searches and retrains as it advances, tracking when the decay trigger fires and whether pool hit rate recovers after each re-search, compared with `k/1000`.

## 5. Repository changes this implies (none made; each waits on the owner's yes)

1. `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md` says promotion needs validation on "REAL draws" by Chapter 13 (`:219`). The owner's intent (15:46) is that walk-forward on back draws is the gate; Chapter 13 keeps grading live draws afterwards. Consistent with S176/S179's "audit-only until a walk-forward baseline exists" (`docs/CHAPTER_13_AUDIT.md:90,192`). Amendment owed.
2. The same contract does not say selfplay runs continuously, and its reward list is proxy measures only. Owner intent: continuous; lead proposal: reward by hits on historical draws selfplay may use.
3. The fact file (`tfm-project-facts`) says the CA draw-procedures PDF is not in the repo. It is. Correction owed, in all three copies.
4. `CLAUDE.md` / the fact file should carry §2 of this note so every session starts from it.

Design rule the lead will hold to: the gate's draws must be ones selfplay never scored itself on.
