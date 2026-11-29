# Owner correction to Team Beta's Chapter 14 research proposal v1.0

**Date:** 2026-11-29 (owner, 09:14–09:18 PST). **Applies to:** `archive/TFM_CHAPTER14_RESEARCH_PROPOSAL_v1_0.md`, section 3.2. Beta's v2.0 (`TFM_CHAPTER14_RESEARCH_PROPOSAL_v2_0.md`, sections 2, 3.3, 6.3) takes this correction in.
**Status:** owner intent, recorded by Team Alpha. Research only; no work authorised by this note.

## What Beta wrote (v1.0)

Section 3.2: "TFM cannot manufacture new authoritative outcomes by simulating hypotheses. Synthetic runs are useful for software tests and controls, while historical observations supply the empirical experience."

## Owner's correction

Michael, 2026-11-29, on the claim that TFM's experience is limited to history: "not true- thats why we have self play". And on the role of practice streams: "Thus allowing TFM to 'learn HOW to learn'".

His design, as already recorded (owner notes of 2026-11-27):

- Selfplay "allows unlimited plays throughout the past and future". Feedback is not limited to two live draws a day.
- Selfplay asks for practice streams. They live in a separate "test lottery": their own folder path and their own hashes, with Steps 1–6 pointed at them the same way as at the real draws. "The only difference is that one is used for the prediction pool and the other data is for learning."
- WATCHER runs Steps 1–6 on a practice stream; the grader scores against the sealed answer.
- Anything selfplay finds must still pass walk-forward on real back draws before WATCHER applies it.

## What this changes in the proposal

1. Practice streams are a learning source, not only software tests and controls. On a practice stream the answer is known, so TFM can try different ways of learning (window sizes, thresholds, features, model settings, regime-change response) and see which ones find what was planted. That is "learning how to learn".
2. The real back draws keep their role: the walk-forward gate checks that a method learned in practice carries over. Nothing is promoted on practice results alone.
3. For the Chapter 14 extension itself: practice streams, where the right answer is known, are the cleanest place to learn which Chapter 14 diagnostics actually signal a good or a bad learner.
4. The AlphaGo Zero comparison gets closer, not weaker: unlimited self-generated practice is something both systems have.

## Unchanged

- Practice streams and real draws stay separate (the "test lottery" separation).
- The promotion gate is walk-forward on reserved real back draws; Chapter 13 grades live draws.
- The yardstick: pools beating k/1000 on draws the sieve never saw.

Where the proposal and this note differ, the owner's intent governs.
