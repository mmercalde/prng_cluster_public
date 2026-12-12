# Preliminary note: test lotteries (practice streams, PIECE-MATCHER) and how they stay apart from the real draws

TFM | 2026-11-27 | Prepared by Claude (Team Alpha lead) for Michael, at his request (16:05 PST).
**Preliminary.** This is a note, not a design and not a ruling. Nothing here is built. It records the picture agreed in chat on 27 Nov so the work can be placed on the to-do list and planned later. Other items come first.

## 1. Owner's words (2026-11-27, PST, verbatim)

- 15:54: "is practice streams also related to the piece-matcher? Also - HOW does practice stream get run by the autonomy"
- 15:58: "your vision sounds very solid- Steps 1-6 are almost a callable script that can run whenever required- watcher the inteligence- Heres my question What keeps practice streas/piec-matcher seperate from the real draws-i can see how the learning trees/NN could utilize the data that is extracted but what keeps everything seperate?"
- 16:02: "Would createing the practice streams/piece-matcher as a \"test lottery\" work to keep them seperated- currenty we have the real date from the draws in a folder adn steps 1-6 all use that folder or folder path with all the require hash-ect- wouldnt we just need to create a different \"draw(s) the only difference in that one is used for the prediction pool and the other data is for learing."
- 16:05: "ok- lest get a preliminary document written up and placed properly in the todo list- i think we stll have some other high priority things to do first."

**What these decide:** the picture is Steps 1 to 6 as a callable script and WATCHER as the intelligence that decides what to call it on. Practice streams and PIECE-MATCHER material are kept apart from the real draws by treating each as its own "test lottery". This note is to be placed on the to-do list; it is not next.

## 2. What the pieces are

- **Selfplay** replays the real draw history to find better windows and settings. It reports; it does not change the main code.
- **Practice streams** are made-up draw histories from a generator we choose, with masking we choose. We know the answer, and they are unlimited. Library built 23 Nov, parked on the private branch `practice-streams` (`f2c3b1e`), not landed: `scripts/practice/practice_streams.py`, 21 gates, 37 mutants. Design note on that branch: `docs/drafts/masking_v1/DESIGN_PRACTICE_STREAMS_20261123.md`.
- **PIECE-MATCHER** is Michael's own idea, kept as separate code, meant to uncover possible masking in the outputs. Its searches found the anomalies and left one candidate mask on record: stride 6 for midday, 36 for evening, a separate machine per session. The first practice streams carry exactly that mask (`pm_tight_spec`).
- **The plan Michael called "Sounds solid" (23 Nov 18:46):** a scout model trains on practice streams with known masks and proposes; PIECE-MATCHER's exact search judges; a confirmed mask becomes a switch on the sieve; the proof stays the pools on unseen draws. Caution on record: when the scout idea was first described he said "Not exactly what I meant." Confirm with him before building on it.

## 3. How the autonomy would run a test lottery (proposal, not built, not ruled)

Today nothing in WATCHER or selfplay calls the practice library. It can write a practice dataset to a folder and that is all.

1. Selfplay asks the practice library for a stream with a chosen mask (1 to 2 seconds, measured by the library's own benchmark).
2. WATCHER runs Steps 1 to 6 on that test lottery, exactly as it would on real draws.
3. The grader opens the sealed answer and scores the pools.
4. Selfplay keeps what worked and tries the next setting. This is where it gets unlimited rounds.
5. Anything that looks good on a test lottery must still pass the gate: walk-forward on real back draws.
6. WATCHER applies what passes, with Michael's approval for now.

## 4. How they stay apart: one folder per lottery

**Michael's idea, adopted:** each lottery is its own folder, and Steps 1 to 6 are pointed at one lottery at a time. The steps do not need to know which kind they are running.

**What already exists (landed):**
- The real draws are reached through one pointer file that names an exact, frozen file by its hash; a run reads it once at the start and records the hash with its results.
- The survivor store only accepts a run whose dataset hash matches what it already holds.
- The practice library writes to its own folder with its own list of hashes and a sealed answer file.

**What does not exist yet:**
- Only the input side is a folder. The outputs are in fixed places in the project whichever draws were used: the saved models, the diagnostics folder, the health check's counters, the search studies, the selfplay and Chapter 13 state. Two lotteries would write over each other's results. [The list of fixed paths is UNVERIFIED: no search was run for this note.]

**The build, in plain terms:**
1. A lottery folder holds everything for that lottery: draws, pointer and hashes in; survivors, models, diagnostics, counters and studies out.
2. Every step takes the lottery as a setting and reads and writes only inside it.
3. Results carry the lottery's name and hash, and a loader refuses anything from a different lottery.
4. Chapter 13's live grading reads only the real lottery.
5. Only ideas cross between lotteries, never data: a setting, a window, a mask switch or a proposal may cross; survivors, scores and trained ranking models may not. Anything that crosses passes the walk-forward gate on real back draws first.

**Lead's position on the trees and the neural net:** the real lottery is used for both learning and the pools (the ranking models learn from real survivors). The test lotteries are where the system practises and learns which settings and masks work. A ranking model trained on test-lottery survivors should not rank real survivors. The scout is the one model trained on test lotteries that then looks at real draws, and it only proposes. Michael has not ruled on this wording; his 16:02 sentence ("one is used for the prediction pool and the other data is for learing") should be confirmed against it before design.

**Side benefit:** any other real draw history could be added later as one more lottery folder, with no new design.

## 5. Where this sits on the to-do list

- **Item 6 (loop wiring)** gets two parts added: (a) one folder per lottery, inputs and outputs inside it; (b) the runner that takes a test lottery through Steps 1 to 6 and the grader (the practice note's PRAC-3), and the switch register (PRAC-4).
- **Item 8 (practice streams)** keeps the scout model, the measurement ladder on practice streams, and the real-data run around the two anomaly windows (needs Michael's go).
- **First step when item 6 starts:** one read-only agent lists every fixed path in Steps 1 to 6, so the size of the job is known before anything is decided.

## 6. Open with the owner

- Practice-stream questions Q2 to Q5 (design note section 9). Lead's recommendations given 27 Nov 15:52, not yet answered: Q2 decide at the real-data stage; Q3 processor generation first; Q4 yes to the switch register, as part of item 6; Q5 stay with the installed packages. Q1 (may the current loop run on practice streams) dropped off the waiting list between 23 and 24 Nov and no answer was found: ask again.
- Whether the scout plan is what he meant (section 2).
- The wording in section 4 on what the test lotteries teach.

## 7. Not searched for this note

The repo for fixed output paths; the private branches other than `practice-streams`; the PIECE-MATCHER code and record index; `CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md`. A prior-record search is owed before any design.
