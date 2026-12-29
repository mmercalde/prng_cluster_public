# One Telegram text when WATCHER has used up its retrains without a hit (landing set, finisher, 2026-12-28)

**No switch of its own.** It speaks only where WATCHER is the approver (`trigger_approver.retrain` = `watcher`). `watcher_policies.json` ships `person`, so with the settings on main no text is sent. In a practice workspace set to `watcher` it acts from the first limit reached after the landing.

**What TFM can do with it.** When the limit of retrains in a row without a counted hit is reached (`CAP_REACHED`, three by the settings on main), the owner gets one Telegram text. Before, there was a notice in the approver's state file and a line in the log, and nobody was told. Predicting and grading go on as before.

**The four forms of the text.** Real draws, hold stands: it asks for action and names `watcher_agent.py --step1-search-open`. Practice: it says practice run, made-up draws, nothing to do. Hold ended by a counted hit in the same look: it says so, nothing to do for this hold. The same with a newer hold: it adds that the newer hold has its own text.

**What it does not touch.** No decision, saved record, return value or claim of the approver changes; a text that fails gives one log line (Beta, X-M1-CAP-TEXT R3, Q3).

**Files.** `agents/watcher_dispatch.py`, `agents/watcher_trigger_approval.py`, and the tests `tests/test_watcher_trigger_approval.py`, `tests/test_practice_loop_item54.py`. `package_cap_text.diff` is the package Beta read in its third review, sha256 `f13378ed16665781fb19abbbba07b3fc86827946ca126e0af7c1f19cbfe2d752`.

**Limits, stated (no LIVE objection remains):**
1. Limits 1 to 6 of the R3 request, `docs/exchange/to_beta/X-M1-CAP-TEXT_R3_ALPHA_REVIEW_REQUEST_one_text_asks.md`: a kill between saving and sending loses the text; the claim is held for the time of one process start; a failure of the script behind `notify_telegram` is not seen; the word practice comes from the caller; no second text if the limit is raised and reached again without a hit; an interrupt in the sender ends the look after the state is saved.
2. Beta's one suggestion, on words, not taken into the package: if the second of two texts fails, the first still says that the newer hold has its own text. Beta's wording: "WATCHER recorded a newer hold during this same check." It stands as an open line in row B225.

**Who built and read it, all Claude:** s928a built it; s930a attacked it; the lead wrote the rounds after Beta's answers; s953a read the third round, and its one gap was worked in by the lead (one sentence and one key, read after that by Beta only). Beta: X-M1-CAP-TEXT R1, R2, R3, all three on main.

The older page here, `READY_s928a.md`, describes the first form. Where they differ, this page and the R3 request hold.
