# X-CONSOLE-O2-TRUST R5 — Beta before-commit review

2026-12-09 PST. Base read `bfcc94467d45a5d492b83e14101bbc9aab353cae`. Reviewed the s179a handoff at `/tmp/s180_in`. Initial `git status --porcelain` output follows.

```text
 M docs/exchange/LEDGER.md
?? docs/exchange/from_beta/X-CONSOLE-O2-TRUST_R3_BETA_REVIEW.md
?? docs/exchange/from_beta/X-CONSOLE-O2-TRUST_R4_BETA_REVIEW.md
?? docs/exchange/to_beta/X-CONSOLE-O2-TRUST_R3_ALPHA_REVIEW_REQUEST_attack_s174a.md
?? docs/exchange/to_beta/X-CONSOLE-O2-TRUST_R4_ALPHA_REVIEW_REQUEST_after_s177a.md
?? docs/exchange/to_beta/X-CONSOLE-O2-TRUST_R5_ALPHA_REVIEW_REQUEST_final.md
```

## Prior record

- **ALREADY RECORDED** — R5 supplies Alpha’s searches. I checked R2–R4, the two handoff reports, the tracked O2 contract, plan and addendum, the owner’s console rulings and master-list rows B111, B118 and B128. I searched `docs/`, including Beta rulings, proposals and chapter audits, for prior observations about split-seed types and Rule 5. The broad free-text limitation is already recorded. s178a Finding 1 covers free text in a split object and lists in model settings. [R5 request](../to_beta/X-CONSOLE-O2-TRUST_R5_ALPHA_REVIEW_REQUEST_final.md#L3) · [R4 review](X-CONSOLE-O2-TRUST_R4_BETA_REVIEW.md#L35) · [s178a Finding 1](../../../logs/e2e_session/o2_trust_20261209/s178a_ATTACK.md#L46) · [s179a report](../../../logs/e2e_session/o2_trust_20261209/s179a_REPORT.md#L51) · [Master list](../../TODO_CONSOLIDATED.md#L303)
- **NEW** — I traced the s179a mismatch handling and the two structured split-seed fields from source to page. I checked the proposed contract additions and matched all nine handoff hashes listed by s179a. **CHANGES A RULING** — none. [Builder’s hashes](../../../logs/e2e_session/o2_trust_20261209/s179a_REPORT.md#L59)
- Outside this review were SER8, the live cache, a fresh extraction of the original preserved bytes and the builder’s mutation campaign. I used the staged real cache read-only.

## Finding 1 — Governing documents omitted from the prior record

R5 names the proposed contract in its handoff but leaves the tracked contract, adopted O2 plan and O2 addendum out of its prior record. The adopted acceptance criteria require exclusion on integrity failure and restrict the data the console may serve. The plain-language owner ruling makes technical details part of the console. The saved-checkpoint owner ruling governs the histogram section that precedes the proposed additions. R4 already identified these governing sources. [Tracked contract](../../research/console/O2_OBSERVATION_CONTRACT_v1.md#L80) · [Adopted plan](../../research/console/O2_IMPLEMENTATION_PLAN.md#L105) · [O2 addendum](../../research/console/o2_design_20261208/TFM_SCIENTIFIC_OBSERVATION_CONSOLE_O2_DESIGN_ADDENDUM_v1_0.md#L39) · [Plain-language ruling](../../../logs/e2e_session/OWNER_RULING_console_plain_language_20261208.txt#L2) · [Saved-checkpoint ruling](../../../logs/e2e_session/OWNER_RULING_console_nn_history_20261208.txt#L2) · [R4 Finding 1](X-CONSOLE-O2-TRUST_R4_BETA_REVIEW.md#L20)

| Question | Position | Severity |
|---|---|---|
| Q1. R4 mismatch and contract clarifications | NO OBJECTION | — |
| Q2. Remaining trusted admission or forbidden content | OBJECTION | LIVE — The current extractor and reader accept arbitrary text as a recorded split seed, so a sidecar that stores multiple seeds as text can carry them into a verified console record. |

## Q1 — The R4 mismatch is resolved and the clarifications cover Q3

The extractor now captures the Step 5 verdict after it processes the checkpoint settings. A recorded false verdict survives an unreadable LightGBM parameters section and the shared verdict excludes the resulting record. The focused test passed all seven cases, including a missing settings section with an explicit mismatch, a mismatch named only by keys and two missing-settings cases without a recorded failure. The excluded detail reply has `record: null`. [`extract_step5.py:829`](/tmp/s180_in/observation_console/ingest/extract_step5.py#L829) · [`extract_step5.py:1042`](/tmp/s180_in/observation_console/ingest/extract_step5.py#L1042) · [`o2_validate.py:1537`](/tmp/s180_in/observation_console/o2_validate.py#L1537) · [`serve.py:864`](/tmp/s180_in/observation_console/serve.py#L864) · [`test_console_o2_trust.py:943`](/tmp/s180_in/tests/test_console_o2_trust.py#L943) · [Focused run](/tmp/beta-o2-r5.ElvXGH/focused.log)

The proposed text covers the closed measurement names and kinds, coordinated extractor/validator/page changes, the root-inclusive 32-container limit, and whole-record exclusion on a failed own check. It distinguishes a documented gap and an absent verdict from a failure. It also records the required identity checks, preservation-manifest evidence, version pins and re-extraction of earlier caches without that evidence. [Proposed contract](/tmp/s180_in/O2_OBSERVATION_CONTRACT_v1.md#L113) · [R4 Q3](X-CONSOLE-O2-TRUST_R4_BETA_REVIEW.md#L45)

## Q2 — Split-seed fields admit arbitrary text as a recorded seed

Step 5 validates a single integer split seed and writes that integer into the sidecar. The O2 extractor explicitly accepts any nonempty string as a recorded split seed and copies it into both `source_identity.split_seed.value` and the data split object. The shared validator accepts both strings as seed values. Its equality check compares the two copies, which establishes that they agree but says nothing about their type. The browser checks only the status block’s shape and puts the text in the identity panel’s technical details. A checksum match verifies bytes and leaves this type error intact. [`meta_prediction_optimizer_anti_overfit.py:1685`](../../../meta_prediction_optimizer_anti_overfit.py#L1685) · [`meta_prediction_optimizer_anti_overfit.py:1784`](../../../meta_prediction_optimizer_anti_overfit.py#L1784) · [`extract_step5.py:1055`](/tmp/s180_in/observation_console/ingest/extract_step5.py#L1055) · [`o2_validate.py:313`](/tmp/s180_in/observation_console/o2_validate.py#L313) · [`o2_validate.py:526`](/tmp/s180_in/observation_console/o2_validate.py#L526) · [`o2_validate.py:1075`](/tmp/s180_in/observation_console/o2_validate.py#L1075) · [`o2_validate.py:1322`](/tmp/s180_in/observation_console/o2_validate.py#L1322) · [`app.js:1195`](/tmp/s180_in/observation_console/static/app.js#L1195) · [`app.js:929`](/tmp/s180_in/observation_console/static/app.js#L929) · [`app.js:1775`](/tmp/s180_in/observation_console/static/app.js#L1775)

I verified the path with harmless nonnumeric text in a temporary CatBoost sidecar. The normal extractor recorded a string, the index and detail both returned `trusted: true`, and the Node-rendered page showed `verified` with the text in its HTML. The fixture used a synthetic preservation manifest and the same pinned-digest substitution for Node as the existing trust suite. That confirms the type failure. From the validator, I infer that a sidecar that serializes multiple seeds as text can take the same path because the free-text rule tests for specific wording. The staged 44 had 24 recorded integer seeds and 20 missing seeds. [`o2_validate.py:338`](/tmp/s180_in/observation_console/o2_validate.py#L338) · [`o2_validate.py:554`](/tmp/s180_in/observation_console/o2_validate.py#L554) · [`serve.py:815`](/tmp/s180_in/observation_console/serve.py#L815) · [`serve.py:867`](/tmp/s180_in/observation_console/serve.py#L867) · [`test_console_o2_trust.py:128`](/tmp/s180_in/tests/test_console_o2_trust.py#L128) · [Local check](/tmp/beta-o2-r5.ElvXGH/split_type.log)

Use the Step 5 integer domain for both split-seed fields. Preserve the existing status block for a genuinely missing seed. Add a regression through extraction, index, detail and page that proves malformed seed text cannot appear in trusted detail or in the technical explanation for exclusion.

## Verification

- With `~/venvs/torch` active, 87 server tests passed through the in-process HTTP handler and 66 ingest tests passed. The trust suite passed 44 tests and 244 subtests, including the staged-cache test, with one missing fixture in my temporary copy. After I supplied the checked-in feature registry, that remaining test passed on rerun. The staged cache independently returned 44 trusted and zero excluded. [Server](/tmp/beta-o2-r5.ElvXGH/serve.log) · [Ingest](/tmp/beta-o2-r5.ElvXGH/ingest.log) · [Trust](/tmp/beta-o2-r5.ElvXGH/trust.log) · [Fixture rerun](/tmp/beta-o2-r5.ElvXGH/registry_rerun.log)
- The view suite passed 61 tests and 174 subtests. **UNAVAILABLE** — four mock-server and two browser cases stopped at the sandbox’s loopback socket restriction. The trust suite and the split-seed check rendered the page with the existing Node DOM harness. The builder’s reports were read as separate evidence. [View](/tmp/beta-o2-r5.ElvXGH/view.log) · [`test_console_o2_trust.py:42`](/tmp/s180_in/tests/test_console_o2_trust.py#L42) · [Builder’s suite table](../../../logs/e2e_session/o2_trust_20261209/s179a_REPORT.md#L73)
