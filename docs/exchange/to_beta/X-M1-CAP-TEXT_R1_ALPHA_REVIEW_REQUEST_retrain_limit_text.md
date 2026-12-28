# X-M1-CAP-TEXT R1: Alpha review request. CODE review before commit: one Telegram text when WATCHER reaches the limit of three retrains without a counted hit

## Prior record
Searched on `9691f25` by the builder (s928a) and again by the attacker (s930a); their search lists stand in their pages (below).

| Where | What | Label |
|---|---|---|
| `docs/TODO_CONSOLIDATED.md:530` (B129) | after three self-started retrains in a row without a counted hit WATCHER asks a person once and keeps grading, no halt file | ALREADY RECORDED; the notice `CAP_REACHED` and `cap_notified` are on main (item 25) |
| The advisor's ruling of 2026-12-24, 10:04 AM, on that row, repeated 2026-12-27, 3:44 PM | the one question to a person is one Telegram text and a log line | the order; the log line is there, the text is built here |
| The owner, 2026-12-27, 8:43 PM | "Prioritize the four completed code packages for Beta review." | why it comes now |

**Not searched:** the owner's ruling files under `logs/`, the hosts, the private repository.

## Request
- **Review class: BEFORE COMMIT.** Base `9691f25ce190afaf4a60a8361cef4758ec5ded0d`. Main is `99976d3`, documents only behind it; the package applies there too.
- **Under review:** `package_cap_text.diff`, sha256 `70bf6d3d7c23e981b888bd9342bfb94bc021ba162c15b456c744b62efc399ba3`: `agents/watcher_dispatch.py` (12 lines in, 1 out), `agents/watcher_trigger_approval.py` (21, 2), two test files. No policy file changes.
- **Review clone:** `/mnt/scratch/beta_copies/captext-r1-20261227` (`9691f25` with exactly this package laid in, tree `546fdac1e793729faf75a60800c545f3db511bd6`); the package beside it, `/mnt/scratch/beta_copies/package_cap_text.diff`.
- **Pages and logs:** `/home/michael/tfm_inbox/kr/s928a/docs/drafts/m1_cap_text_s928a/READY_s928a.md`, `/home/michael/tfm_inbox/kr/s930a/docs/drafts/m1_attack_cap_text_s930a/ATTACK_s930a.md`; the logs of the last form, `/home/michael/tfm_inbox/vm/lead_20261224/s933_tests/cap/`.
- **Boundary:** write nothing but your review file. **Send no real text:** `/usr/local/bin/cluster_notify.sh` exists on this machine; any probe needs a stand-in for `watcher_agent.notify_telegram`. No daemon, no training, no pipeline step, no card, no rig.
- **Who did what, all Claude:** s928a built it; s930a, who wrote none of it, attacked it: BREAK 0, GAP 1, NIT 6. The lead closed GAP 1 and NIT 5 in the words of the text. **No second agent has read those words; you are their first independent reader.**

## What TFM can do with it
Today, when three retrains in a row bring no counted hit, WATCHER approves no more and says so only in its state file and its log. With the package the owner's phone gets one text: which run, that no more retrains are approved until a counted hit, that predicting and grading go on, and how a new search is opened. A practice run says that it is practice and names its own way.

**What turns it on:** nothing of its own. The limit can be reached only where `trigger_approver.retrain` is `watcher`; it ships `person`.

## How it works
1. `_trigger_approval` hands `cap_text` to `process` (`agents/watcher_dispatch.py:969`, `:981`); every other caller hands nothing and nothing changes for it.
2. `_cap_texts` (`agents/watcher_trigger_approval.py:1115`, used at `:1141`) counts the saved notices when a look begins and sends one text for each `CAP_REACHED` that this look has saved. State first, text after; a text that fails is one log line.
3. The text goes through the existing `notify_telegram` and `safe_text`; it holds no draw, stream or file name.

## Questions
- **Q1.** Can one limit bring two texts, or a text without a saved notice?
- **Q2.** Can the text, its failure or its slowness change a decision, a saved record, an exit code or the claim?
- **Q3.** At `person`, and for every other notice: is anything different from `9691f25` but two more reads of the state file when something is kept or unfinished?
- **Q4.** Is each sentence of the two forms of the text true where it is sent?

## Limits
1. A kill between saving and sending loses the text; notice and log line stay, no later look sends it.
2. `notify_telegram` does not see a failure of the script behind it, as with every other text.
3. "Practice" comes from the caller, the practice loop. If the limit were reached in a practice workspace by the daemon, the text would not say practice.
4. If the owner raises `max_streak` after a limit and the new limit is reached without a hit in between, there is no second notice and so no second text; that is main's behaviour of `cap_notified`.

## Tests on exactly this package (VM101, processor only, made-up data; a guard refuses every start of `cluster_notify`)
| File | Result |
|---|---|
| `test_watcher_trigger_approval` | 251 passed |
| `test_practice_loop_item54` (whole, the new practice case in it) | 75 passed |
| `test_retrain_histories`, `test_watcher_safety_repairs`, `test_why_report_flags`, `test_practice_random_control` | 257 passed, 21 of 21, 32 passed, 34 passed |

The four new cases were red before the package and are green with it (s928a). Three planted faults of the builder and two of the attacker, each caught, on the form before the lead's words.

Not run on this form: the other tests that name a changed file; they belong to the landing proof.

## Logs, sha256
- `approval.log` `42e4cb3bcb62dc373da40e7877c9e4a343f1546cea839cd45471e7dd3ca609df`
- `control.log` `510465074601157b2a2a8f2153605a0d29dd9adb11cbf55a34354e3f23fdb00f`
- `flags.log` `8d2e3431dc63a1eb4060914cc988a8756b9cd7402d2fca4c79655eebf721ec09`
- `histories.log` `de4858d19deb0244558be1134532207665be07f2f742dfcc11eac094d0fa4af1`
- `item54.log` `dda20fada0ae3038a62dd98caf0b0f19d183b7882aee4a6cc0e61d78948db6cd`
- `repairs.log` `d1b80f88c18cf49882b4ab94a2fe0b26550f84559136b55486e7bda73203d0bc`

This package measures no hit rate.
