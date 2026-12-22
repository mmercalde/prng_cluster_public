# U4 checklist lines from the U2 landing (s523a)

Base: 13a9023c5e0429ea478d85597e8829dbb420aef1

U4 (the caller of U2, not built) gets these lines. Order: owner 2026-12-21 5:08 PM block, items 2 and 3
(`~/tfm_worktrees/_briefs/20261221/blk1708.txt:10-11`; RF:4195-4196). R2 = `docs/exchange/from_beta/X-U2-DRAW-SOURCE_R2_BETA_REVIEW.md`.
D = `utils/draw_source_decide.py` as landed by `package_s515a.diff`.

| # | Line for U4's checklist | Source |
|---|---|---|
| U4-1 | **Dry-run replay with a shrinking official history.** The dry-run replay includes runs where the official page's history stops reaching dates it reached before. It counts the keys accepted in one run and then skipped as never drawn in a later run (the intersection of earlier accepted but unappended keys with later committed skips; keys and source coverage only). If the count is not zero, it comes to the owner with a recommendation before the first real stage. | 5:08 PM item 2 (RF:4195); item 1 (RF:4194): a stated limit, measured in the dry runs. Beta R2:55, R2:63-72 (Q2/Q4 probes and the recommendation at R2:72). READY_s515a_corrected limit 7. |
| U4-2 | **Register `never_drawn_wait_seconds` in the committed scraper configuration** (start value 604800, owner 3:37 PM ruling 3, RF:4100), with U2's other three waits (`official_late_notice_seconds`, `official_late_repeat_seconds`, `stall_notice_seconds`; D:372-373). Each is required before any request; a missing or malformed value refuses the run before any request; the config's sha256 goes into the local step record and the stage report. The config file named in REV9 (`configs/scraper_6p2.json`) is ignored by `*.json` and needs a `!` line to be tracked (REV9:3058). | 5:08 PM item 3 (RF:4196). REV9 section 12, lines 3058-3066 and 3070-3072 (read-only copy `~/tfm_worktrees/u2-beta-r1-20261221/docs/drafts/u2_beta_r1_20261221/governing/CLAUDE_CODE_INSTRUCTIONS_S172_PHASE_6_P2_SCRAPER_REV9.md`, sha256 `d249f7ed…`, matches row C25). Beta R2:5 (finding 1), R2:96 ("No caller-level registration was demonstrated"). |
| U4-3 | **Beta's Q3 test, the +6 h case.** Skip wait set to 2 h; the official site shows only the evening at +6 h; the skip passes the midday before the 24 h backup window opens (a first midday posting at +12 h would then be too late). The test pins what U2 does in that case. | 5:08 PM item 3 (RF:4196). Beta R2:74. The shipped 2 h test runs at +25 h (`tests/test_u2_round3d_s515a.py:159-167`). |
| U4-4 | **Beta's Q3 test, its twin.** The same, with only lotteryextreme showing the midday: lotteryextreme is `not read`, but the key enters `dec` and holds as `OFFICIAL_NOT_YET` (D:598-599, 605-607, 624-625, 654-657, 687-689 in Beta's clone). | 5:08 PM item 3 (RF:4196). Beta R2:74. |
| U4-5 | **Note: `int` subclasses pass the bounds check.** D:395-397 rejects `bool` but accepts any positive `int` subclass, not only a plain `int`. Ordinary JSON integers are not affected. U4's config loader passes plain `int` values. | Beta R2:74 ("D:395–398 rejects booleans but accepts positive `int` subclasses"). Not ordered as a fix; recorded as a note. |

Not ordered, recorded for U4's config review: Beta suggests flagging a skip wait shorter than rule 3's wait in
configuration review (R2:74, "flag a shorter skip wait in configuration review"). The owner set two starting values and
no order between them (RF:4100). This is a suggestion only; the 5:08 PM block does not order it.
