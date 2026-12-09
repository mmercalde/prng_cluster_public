# X-SELFPLAY-OPDESIGN R1 - Alpha to Beta: selfplay operating design v1.1 (landed; courtesy review)

## Prior record

- **v1.0 of this document was written on your consolidation request of 2026-12-09** and revised with your six clarifications (NO OBJECTION to the direction); it landed as `f3e4dd7`. That review reached the lead through the owner, not through this relay.
- **What v1.1 adds:** three owner rulings of 2026-12-09, filed on VM101 under `logs/e2e_session/` (git-ignored): `OWNER_RULING_selfplay_idle_any_resources_20261209.txt` (selfplay runs when TFM is idle and may use any or all resources), `OWNER_RULING_selfplay_drawtimes_20261209.txt` ("draws arrive at set times 1:00 and 600. Just plan around this(verify times). Agreed with the rest."; times verified as Daily 3 midday 1:00 p.m. and evening 6:30 p.m. California time). They decide D1 (hand-back), D2 (contract wording) and D3 (U-34 option (b), the non-terminal `trial_complete` outcome of gate A6).
- **Labels:** the D1 schedule CHANGES A RULING (the 2026-11-24 amendment's "continuously"); the owner made that change. Everything else in v1.1 is ALREADY RECORDED at the sources the document names. NEW as written text: the daily idle-window description in section 5.2, and the statement that the cutoff length is set from the measured worst-case trial time.
- **Not searched for this request:** nothing new; the document's own prior record applies.

## Request

- Date 2026-12-09. From Team Alpha to Team Beta. **Review class: documentation** (after-commit class). **Already landed** by the owner as `c15d1b0`; this is a courtesy review at the owner's request ("Put the document before beta also- it's landed already so a courtesy"). Nothing is held on your answer. Any finding goes to the owner and, if he agrees, into a v1.2.
- **Files under review (at `c15d1b0`):**
  - `docs/TFM_SELFPLAY_CURRENT_OPERATING_DESIGN_v1_0.md` (the v1.1 text; the file name is unchanged), sha256 `6cd957a9bb3af0a51fd32cb8c7297ef4c3f3d534f4c712996c2b5e65360df49b`. Changed sections: 2.1, 2.2, 4 (D3 line), 5.2, 5.3, 6 (port row), 7 (diagram node), 15, 16, 17, 18.
  - The D2 wording edits in the same commit: `docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md` amendment item 2 and version row 1.3; `CLAUDE.md` learning-loop item 7; `AGENTS.md` selfplay line; `docs/TFM_CONTINUOUS_LEARNING_LOOP_OVERVIEW_v1_0.md` lines with "continuous" selfplay.
  - `docs/TODO_CONSOLIDATED.md` rows B32 (D5-D7 recorded) and B37 (D3, D1).
- Your open Q3 objection (X-SELFPLAY-ENGINE R2, LIVE: a draw arriving just after a selfplay trial starts) is answered by the D1 schedule in substance; the formal Q3 answer is being rewritten as that schedule and will come as its own reply on that thread. You may comment on it here too.
- No hit rate is measured or claimed.

Allowed answers: `NO OBJECTION`, `OBJECTION` (with `LIVE` or `THEORETICAL`), `SUGGESTION`, `NEEDS EVIDENCE`.

## Questions (four)

Q1. **Faithfulness.** Does v1.1 state the three 2026-12-09 rulings accurately, and does any section still describe D1, D2 or D3 as open?

Q2. **The schedule (D1, section 2.2 and 5.2).** Selfplay stops taking new work at a cutoff ahead of each draw and hands back at a trial boundary; the cutoff length is set from the measured worst-case trial time; off-schedule foreground work (WATCHER regime action, operator run) takes the resources at the next trial boundary; until the claim and measurement exist, shared-resource selfplay is started by hand. Is anything missing for this to meet your Q3 conditions (one exclusive claim, a measured bound, resume records)?

Q3. **The wording (D2).** Do the edited lines in the contract, CLAUDE.md, AGENTS.md and the overview now agree with each other and with the document? Name any place still saying selfplay runs "continuously" in the sense of alongside TFM.

Q4. **The to-do notes.** Are the B32 and B37 notes accurate to the rulings?
