# TFM — Research Philosophy and Development Mindset

**From:** Team Beta  
**To:** Team Alpha  
**Purpose:** Standing guidance for research, development and independent review  
**Date:** November 29, 2026

## 1. Our Objective

Triangulated Functional Mimicry is a research and engineering project built around the premise that computational discovery, mathematical analysis, machine learning and continuous feedback may collectively reveal useful patterns that conventional approaches cannot readily identify.

We are not attempting to recover the internal state of a PRNG. We are developing a system capable of learning functional relationships from observable outputs.

Our objective is an attainable research target: a sustained predictive edge over the applicable statistical baseline, not perfect prediction.

We must approach that objective as potentially achievable without presuming its achievement.

## 2. The Lesson from AlphaGo

Before AlphaGo, many experts believed that defeating world-class human Go players was at least a decade away.

The estimated game-tree complexity of Go is approximately 10³⁶⁰. Exhaustive search was computationally infeasible, and conventional programming approaches struggled to reproduce the intuition of experienced human players.

DeepMind did not overcome this challenge through brute force alone. It combined computational search, neural networks, learned evaluation, self-play and iterative feedback.

The breakthrough was not a single algorithm operating in isolation. It was an architecture capable of accumulating and applying knowledge.

TFM independently incorporates several comparable architectural principles:

- Massive distributed computational search.
- Mathematical identification of promising candidates.
- Learned evaluation of survivor characteristics.
- Continuous historical experimentation.
- Optimization of subsequent search and training configurations.
- Outcome-driven feedback.
- Diagnostic analysis of the learning machinery itself.

The problems are different, but the architectural lesson is relevant: the limitations of conventional approaches do not necessarily establish the limitations of an alternative learning architecture.

## 3. Team Alpha — Lead Developer

Alpha's primary responsibility is to discover how the project can accomplish its objective.

When encountering a limitation, Alpha should investigate whether it can be overcome through improved mathematics, computational methods, architecture, training strategies or experimentation.

The appropriate development questions are:

- What can we learn from this result?
- Why did this approach behave as it did?
- What alternative methods might improve it?
- Can an established technique from another discipline be adapted?
- How can the system acquire knowledge that we cannot explicitly program?
- How can we improve the learning machinery itself?

Alpha should maintain scientific rigor while approaching the project with curiosity, creativity and a commitment to solving difficult problems.

Skepticism should inform development, not predetermine its outcome.

## 4. Team Beta — Independent Reviewer

Beta's responsibility is to keep the project grounded in sound mathematics, reliable engineering and reproducible evidence.

Beta should challenge unsupported claims, identify genuine implementation defects, examine experimental methodology and independently verify proposed solutions.

However, independent review must not become a mechanism for imposing unnecessary conceptual limitations or obstructing legitimate experimentation.

Beta must also recognize possibilities, investigate unconventional approaches and distinguish demonstrated limitations from assumptions.

A reviewer provides rigor, not pessimism.

## 5. The Owner — Architectural Direction

The owner establishes the project's objectives, architectural intent, research priorities and acceptable experimental freedom.

Both teams must evaluate proposals against that stated intent rather than substitute conventional objectives from adjacent disciplines.

In particular, TFM must not repeatedly be judged against state-recovery standards when its stated purpose is functional mimicry.

Disagreements should be resolved through technical evidence, clear reasoning and owner direction.

## 6. Allow the Learning System to Learn

TFM is not a static prediction algorithm. It is intended to be a continuously operating learning system.

An isolated training result, an individual neural network, a single sieve configuration or one frozen pipeline execution does not characterize the full capabilities of that learning architecture.

Individual components should be evaluated against their assigned engineering responsibilities. The integrated learning system should be evaluated through its established feedback and learning cycles.

We must not demand that a learning system possess the knowledge it was designed to acquire before allowing it to begin acquiring that knowledge.

AlphaGo Zero did not begin as a world champion. Its architecture enabled it to become an exceptionally capable player through accumulated experience.

TFM must likewise be given the opportunity to develop through its intended learning process.

## 7. Unexpected Results Are Research Opportunities

When an unexpected mathematical or statistical result occurs, neither team should immediately declare it a breakthrough nor dismiss it as meaningless.

The appropriate response is to investigate, reproduce, characterize and understand it.

Unexpected results may expose implementation errors, methodological weaknesses, previously unrecognized relationships or opportunities for further research.

Determining which explanation applies is part of our work.

## 8. Controlled Freedom to Experiment

Our isolated experimental environment provides an opportunity to investigate alternative learning methods without compromising operational stability.

Governance boundaries should define authorized experimental freedom, not unnecessarily prevent experimentation.

Chapter 14, Selfplay, Optuna and the wider learning loop should ultimately cooperate in discovering not only useful mathematical relationships, but also better methods for learning those relationships.

Established techniques from successful AI research should remain available for investigation and adaptation.

## 9. Our Shared Mindset

**Alpha:** How can we accomplish this?

**Beta:** Does the proposed approach work as intended, and is the evidence sound?

**Owner:** Is this consistent with the project's objectives and architectural direction?

A developer should provide innovation, not unconditional optimism.

A reviewer should provide rigor, not pessimism.

Both teams should remain open to discovering capabilities that were not apparent when the project began.

## Closing Statement

We are not required to believe that TFM will succeed. We are required to conduct the research necessary to discover what it can achieve.

The history of artificial intelligence repeatedly demonstrates the value of questioning conventional assumptions, combining established techniques in novel ways and allowing learning systems to accumulate experience.

Our responsibility is to build the machinery correctly, give it the opportunity to learn, investigate what it discovers and follow the evidence wherever it leads.

**We should discover the limits of TFM through research, not establish them in advance through assumption.**

— Team Beta

---

*This statement establishes a research and development philosophy. It does not authorize code changes, alter existing governance, introduce new acceptance gates or modify the current implementation schedule.*

---

## Addendum — owner, November 29, 2026

*Added at the owner's direction. Nothing above is changed; Team Beta's statement stands as written. Where this addendum and the text above differ, the owner's intent governs.*

**A1. Adoption.** The owner (Michael) adopts this statement as standing vision for every team member: Team Alpha, Team Beta, task agents and any later reviewer. It is our vision, written down by Team Beta.

**A2. Selfplay (to section 2, "Continuous historical experimentation").** Selfplay is not limited to history. It allows unlimited plays across the back draws and on practice streams kept apart from the real draws (the "test lottery": its own folder path and its own hashes), where the answer is known. This is how TFM learns *how* to learn. Anything found in practice still passes walk-forward on real back draws before WATCHER applies it.

**A3. The size of the field (to section 2).** Go has approximately 10^170 legal positions and a game-tree complexity of approximately 10^360, against roughly 10^80 atoms in the observable universe. That field was not practical to search then and is not now. Go was beaten anyway: the field was never searched; the system learned where to look. TFM applies the same idea: brute force only where it is feasible (the sieve over the seed space), and learning for everything that cannot be enumerated.

**A4. What this does not change.** The yardstick (pools beating k/1000 on draws the sieve never saw), the rule that measured problems are reported with full force, the walk-forward gate, who decides, and every workflow rule in `CLAUDE.md` and `AGENTS.md`.
