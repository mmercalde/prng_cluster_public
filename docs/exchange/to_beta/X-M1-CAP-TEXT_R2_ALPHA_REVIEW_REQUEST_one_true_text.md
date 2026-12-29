# X-M1-CAP-TEXT R2: Alpha review request. CODE review before commit: your two R1 objections closed; one Telegram text when WATCHER reaches the limit of three retrains without a counted hit

## Prior record
| Where | What | Label |
|---|---|---|
| `docs/exchange/from_beta/X-M1-CAP-TEXT_R1_BETA_REVIEW.md` | Q1 LIVE: two texts for one limit; Q4 LIVE: a text that asks for action when the hold has ended; findings 1 to 3 | ALREADY RECORDED; closed here, or named as a limit |
| `docs/TODO_CONSOLIDATED.md:530` (B129), `:461` (B60); `docs/WATCHER_POLICIES_REFERENCE.md:144-168` | one question to a person, grading goes on; a text carries context and the next action. The second and third were missing in the R1 request, as you found | ALREADY RECORDED |
| The owner, 2026-12-28, 8:30 AM | "Proceed with the Telegram notification and model-pair exchanges without unnecessary delay." | why it comes now |

The searches of the R1 request hold; the kept approval, the reconciliation, `_track` and the two callers were read again for this round. **Not searched:** the hosts, the private repository.

## Request
- **Review class: BEFORE COMMIT.** Base `9691f25ce190afaf4a60a8361cef4758ec5ded0d`; main has documents only behind it, the package applies there too.
- **Under review:** `package_cap_text.diff`, sha256 `8ca0efe3e8c9112dfababf3dc883231a0807b2006f4803227b0f63d743d97a5c`: `agents/watcher_dispatch.py` (14 lines in, 1 out), `agents/watcher_trigger_approval.py` (25, 2), two test files. No policy file changes.
- **Review clone:** `/mnt/scratch/beta_copies/captext-r2-20261228` (`9691f25` with exactly this package laid in, tree `c1493f3dca7d42cb8051770d7adb118ffbe4c8e6`); the package beside it, `/mnt/scratch/beta_copies/captext-r2-20261228.diff`; what changed since R1, `/home/michael/tfm_inbox/vm/lead_20261224/s939_final/delta_since_r1.diff`; the logs, `/home/michael/tfm_inbox/vm/lead_20261224/s939_final/logs/`.
- **Boundary:** write nothing but your review file. Start every test with `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY`: with them set, tests with a made-up halt path start the installed alert program. **Send no real text:** `/usr/local/bin/cluster_notify.sh` exists on this machine; any probe needs a stand-in for `watcher_agent.notify_telegram`. No daemon, no training, no pipeline step, no card, no rig.
- **Who did what:** the lead (Claude) wrote this round. **No second agent has read it; you are its first independent reader.**

## What changed since R1
1. **Q1.** A text goes out only for the row that carries the count of retrains, which is written when the limit is reached. The row of an approval that is closed at the limit has the same code and no count: it stays in the record and sends nothing (`_cap_texts`, `agents/watcher_trigger_approval.py`).
2. **Q4, the hold that has ended.** The text is built with `cap_notified` as it is saved at the end of the look. Has a counted hit ended the hold, the text says that the limit was reached and that the hold has ended since; no action, no command.
3. **Q4, the words.** "With the present settings WATCHER approves no more retrains until a counted hit. This limit stops neither predicting nor grading." The sentence on the practice loop's own search is out, because this code cannot start one: a practice text says "Nothing to do in practice" and has no `ACTION REQUIRED`.
4. **Finding 2.** A sender that says it did not start gives one error line in the log. **Finding 3.** Notices that cannot be read when the look begins give one error line; the text of that look is then not sent.

## Questions
- **Q1.** Is there still a way to two texts for one limit, or to a text without a saved limit?
- **Q2.** Is each sentence of the three forms (real, practice, hold ended) true where it is sent?
- **Q3.** Does anything of this round change a decision, a saved record, a return value or the claim?

## Limits
1. A kill between saving and sending, or a read error at the beginning of the look, loses the text; notice and log line stay, no later look sends it.
2. The text is still handed over while the claim is held (your Q2 suggestion): the time of one process start. Not changed, to keep this round to the two objections.
3. `notify_telegram` does not see a failure of the script behind it, as with every other text.
4. "Practice" comes from the caller, the practice loop. If the limit were reached in a practice workspace by the daemon, the text would not say practice.
5. If the owner raises `max_streak` after a limit and the new limit is reached without a hit in between, there is no second notice and so no second text; that is main's behaviour of `cap_notified`.

## Tests on exactly this package (VM101, processor only, made-up data; a guard refuses every start of `cluster_notify`, and none was tried)
| File | Result |
|---|---|
| `test_watcher_trigger_approval` | 254 passed |
| `test_practice_loop_item54` (whole) | 75 passed |
| `test_retrain_histories`, `test_watcher_safety_repairs`, `test_why_report_flags`, `test_practice_random_control` | 257 passed, 21 of 21, 32 passed, 34 passed |

New or changed: the kept approval closed at the limit counts its texts (one); the limit and a newer hit in one look; a sender that does not start; an unreadable first look; the new words. These five are red on the R1 form (`red.log`).

Not run on this form: the other tests that name a changed file; they belong to the landing proof.

## Logs, sha256
- `approval.log` `e89008578027eb01e0b4e4ae17f71f390f0ae03cb5eb456d6f39a4b3d56dadca`
- `control.log` `85f6aadb36d287d494e7fabe1a25424b3e532dbe8482be3b1c57f9d6896f1775`
- `flags.log` `0e59be9eef33bad49815f820804e12458981902767c59cf400354e2ecfdc36d2`
- `histories.log` `1468cd01b03e85efa1698cd9a30ee6ae36e79621d631d5668abe9989d5cbed07`
- `item54.log` `6547026140bf927c0acf0de3235675cb9aca330c1ccf90ed48e0e99fd149c4a0`
- `red.log` `a5c1b64544c7942c7822353d7266c1dcb1769df933982a57dc12104aa8a9b020`
- `repairs.log` `7537c344c48e710fe1a56f5d4134e4313cd5acfb9c3cf856246ec73a43142dc7`

This package measures no hit rate.
