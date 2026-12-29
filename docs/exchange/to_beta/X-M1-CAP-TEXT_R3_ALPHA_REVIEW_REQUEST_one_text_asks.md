# X-M1-CAP-TEXT R3: Alpha review request. CODE review before commit: your R2 objection closed; two limits in one look give one text that asks and one that says its hold has ended

## Prior record
**Searches by the lead,** on main `167199a`, 2026-12-28, scope `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange`: `grep -rlE "cap_notified|max_streak|CAP_REACHED"`. The reader's own list stands in its page.

| Where | What | Label |
|---|---|---|
| `docs/exchange/from_beta/X-M1-CAP-TEXT_R2_BETA_REVIEW.md` | Q2 LIVE: two identical requests for action after a recovery and a corrected grade; additional finding: a sender that raises skips the later texts | ALREADY RECORDED; both closed here |
| `docs/TODO_CONSOLIDATED.md:530` (B129), `:461` (B60), `:629` (B225); `docs/WATCHER_POLICIES_REFERENCE.md:144-168` | one question to a person, grading goes on; the approver ships at "person" | ALREADY RECORDED |
| The owner, 2026-12-28, 6:33 PM | "Yes to the third fix round for Beta's Q2 and the bounded per-text error handling." | the order |

**Not searched:** the hosts, the private repository.

## Request
- **Review class: BEFORE COMMIT. The third and last relay of this thread.** Base `9691f25ce190afaf4a60a8361cef4758ec5ded0d`; main has documents only behind it, the package applies there too.
- **Under review:** `package_cap_text.diff`, sha256 `f13378ed16665781fb19abbbba07b3fc86827946ca126e0af7c1f19cbfe2d752`: `agents/watcher_dispatch.py`, `agents/watcher_trigger_approval.py`, two test files. No policy file changes.
- **Review clone:** `/mnt/scratch/beta_copies/captext-r3-20261228` (`9691f25` with exactly this package laid in, tree `ec96322771b526ac8e9c18659c533539e815ff29`); the package beside it, `/mnt/scratch/beta_copies/captext-r3-20261228.diff`; what changed since R2, `/home/michael/tfm_inbox/vm/lead_20261224/s953_cap/delta_since_r2.diff`; the logs, `/home/michael/tfm_inbox/vm/lead_20261224/s953_cap/logs2/`.
- **Boundary:** **Never start a program or a test from main's folder or with main on the path:** Step 1's export writes `results/` beside its own program file, and so main's files were changed in X-M1-STEP1-ROWS R1 (2026-12-28, 7:39 PM). For a comparison with main use the base commit in a scratch copy of your own. Write nothing but your review file. Start every test with `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY`. **Send no real text:** `/usr/local/bin/cluster_notify.sh` exists on this machine; any probe needs a stand-in for `watcher_agent.notify_telegram`. No daemon, no training, no pipeline step, no card, no rig.
- **Who did what, all Claude:** the lead wrote this round; s953a, who wrote none of it, read it (`/home/michael/tfm_inbox/kr/s953a/docs/drafts/m1_read_cap_text_r3_s953a/ATTACK_s953a.md`: BREAK 0, GAP 1, NIT 2). Its GAP is worked in: one sentence and one key, by the lead; that last sentence has been read by nobody else.

## What changed since R2
1. **Q2.** Of the new limit rows of one look only the last one can still stand, and only if the saved flag says so (`_cap_texts`, `agents/watcher_trigger_approval.py`). An earlier one is told as ended: "a counted hit has ended this hold since. Nothing to do for this hold."
2. **The order of arrival (s953a's GAP).** The two texts are sent by two processes and can arrive in either order. So the earlier one adds "A newer hold of the same look has its own text."
3. **Your additional finding.** Each text has its own error handling: one that fails gives one error line and keeps no other back.
4. **The test** goes your road: draws 1 and 4 done, 7 killed after its launch intent with an ended Step 5, draw 2 corrected to a hit, the request for draw 10. Two rows, one text that says ended, one that asks, nothing at the next scan; once with a sender that fails on the first text. Both cases are red on the R2 form. Two faults planted by the reader (the final flag on every row; the error handling around the loop again) are caught.

## Questions
- **Q1.** Is there a look in which a text asks for action though its hold has ended, or says "ended" though it stands? By s953a's reading the flag goes off in one place only, after a counted hit, so an earlier row has always ended by one.
- **Q2.** Is every sentence true in each of the four forms (real, practice, ended, ended with a newer hold)?
- **Q3.** Does anything of this round change a decision, a saved record, a return value or the claim?
- **Q4.** The owner's own question (2026-12-28, 6:33 PM): does this package bring in a temporary limitation, a duplicate function or an unnecessary performance restriction?

## Limits
1. A kill between saving and sending, or a read error at the beginning or the end of the look, loses the text; notice and log line stay, no later look sends it.
2. The text is handed over while the claim is held, the time of one process start; a sender that hung would hold it. The installed one does not wait.
3. `notify_telegram` does not see a failure of the script behind it, as with every other text.
4. "Practice" comes from the caller, the practice loop. If the limit were reached in a practice workspace by the daemon, the text would not say practice.
5. If the owner raises `max_streak` after a limit and the new limit is reached without a hit in between, there is no second notice and so no second text; main's behaviour of `cap_notified`. s953a tried a two-line change of it; it changes saved state and is not in this package.
6. A sender that raises `KeyboardInterrupt` or `SystemExit` ends the look with it, after the state is saved and the claim released.

## Tests on exactly this package (VM101, processor only, made-up data; a guard refuses every start of `cluster_notify`)
| File | Result |
|---|---|
| `approval` | 256 passed, 4 warnings |
| `control` | 34 passed, 4 warnings |
| `flags` | 32 passed, 4 warnings |
| `histories` | 257 passed, 4 warnings |
| `item54` | 75 passed, 4 warnings |
| `repairs` | 21/21 PASS |

Not run on this form: the other tests that name a changed file; they belong to the landing proof.

## Logs, sha256
- `approval.log` `fed28c9eedca07b2226c83c78b53a378bbfb260c43f14181b3e7c019ecad7f99`
- `control.log` `03b8903bd9d256aca4d9931654f0380e3cd5e6e768e90f01cec34a5ba5411402`
- `flags.log` `eb5b7786a7d05bfee8812f131768300c548115f4458b6958c951bb8d201de632`
- `histories.log` `aad98a7eec92daefe342a75e2b4b2c98a07d5cb8ed402c7abd5686dfb7b967f0`
- `item54.log` `eaaa894b8617ca648f2c4d19147caa486ab620922e4a4328a16d01f81d7bb12e`
- `repairs.log` `f5a250194575b93e895119d8484df182287b6904ab42b442cbc2db2228d82b91`

This package measures no hit rate.
