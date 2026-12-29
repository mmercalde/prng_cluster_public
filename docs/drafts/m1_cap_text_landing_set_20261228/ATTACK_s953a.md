**BREAK 0 · GAP 1 · NIT 2 — the package can go on.** (The GAP is a wording point with a three-line tried correction; it does not change a decision, a saved record, a return value or the claim.)

## Prior record

Searches run (worktree at base `3d4189e`, tracked files only):

- `grep -rln "cap_notified\|max_streak" docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/PROJECT_FILE_CATALOG.md docs/exchange docs/TB_RULING_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md`. Hits: `docs/TODO_CONSOLIDATED.md:629` (row B225, item 25), the CAP-TEXT R1/R2 requests and reviews, and the JOIN, ITEM25, ITEM25B and ITEM59 exchanges.
- `grep -n -i "raise.*cap|order|out of order|limit [0-9]"` in `docs/exchange/to_beta/X-M1-CAP-TEXT_R2_ALPHA_REVIEW_REQUEST_one_true_text.md` and `docs/exchange/from_beta/X-M1-CAP-TEXT_R1_BETA_REVIEW.md`. I then read R2 request lines 28-40 (its stated limits 1-5).
- `grep -rn "CAP_REACHED|RETRAIN CAP"` in `agents/` and `chapter_13*.py`, to look for another sender of this text.
- `git ls-files | grep cluster_notify`. The repo copy `cluster_notify.sh:56-60` sends with one `curl` per call. There is no lock and no queue.

Documents found that already record the subject:
- `docs/exchange/from_beta/X-M1-CAP-TEXT_R2_BETA_REVIEW.md` (read whole; sha256 `775a89bb…57`). Its Q2 objection and its "additional finding" are what this round fixes.
- R2 request, Limits 1-5. Limit 5 is the raised `max_streak` case. Limit 1 is a kill between save and send. Limit 2 is the sender running under the claim.
- `docs/TODO_CONSOLIDATED.md:629`. The switch `trigger_approver.retrain` ships at `person`, with `max_streak` 3.

Labels for what this report raises:
| Item | Label |
|---|---|
| G1: two texts of one look can arrive in either order; the earlier one does not say a newer one follows | NEW |
| N1: a sender raising `KeyboardInterrupt`/`SystemExit` replaces the look's return with that exception | NEW for the return; the lost text is ALREADY RECORDED (R2 Limit 1) |
| N2: a hanging sender holds the claim | ALREADY RECORDED (R2 Limit 2) |
| A raised `max_streak` gives a second hold with no row and no text (probe P3b) | ALREADY RECORDED (R2 Limit 5); a status, not a finding |
| No CHANGES A RULING item. | — |

Not searched: the host's installed `/usr/local/bin/cluster_notify.sh` (absent on this machine), the ser8 archives, the private repository, project files not in the repository, `logs/` owner-ruling files, live state.

## Inputs and hashes

- `sha256sum -c --quiet SHA256SUMS_lead` in `~/s953a_inputs`: **all OK** (rc 0). Hashes: `delta_since_r2.diff` `65f55343…d3c6`, `package_cap_text.diff` `0bdc0321…e037`, `gitenv15.sh` `9f913578…e17b`.
- The package was applied with `git apply` to a `git archive HEAD` tree in `/tmp/s953a_x/pkg` (`--check` passed). Hashes of the files after applying: `agents/watcher_trigger_approval.py` `7260e71f…1998`, `agents/watcher_dispatch.py` `19997caa…d22`, `tests/test_watcher_trigger_approval.py` `4179fe86…acdc7`.
- `gitenv15.sh` was not needed. The file I ran needs no git checkout.

## Answers to the questions, in order

### 1. Is every text true at the moment it is sent? Yes, for every road I could build. Reading and run.

Reading (`agents/watcher_trigger_approval.py`, package tree):
- The flag is set to True only in `_cap_notice` (`:529-532`), and only together with a new `CAP_REACHED` row that carries a streak. It is set to False only at `:571`, after a newer counted hit has brought the streak under the cap. Nothing else writes the flag. `limits["global"]` is created only by `setdefault` (`:537`) and is never removed.
- From this follows, inside one look:
  - If the flag is True at the end, the last new row is the one that set it, and it still stands.
  - Any earlier new row was followed by another row, and the flag had to go False in between. That takes a counted hit (`:571`), so every earlier row really has ended.
  - If the flag is False at the end, every new row has ended.
- So the rule at `:1130` (`active = row is rows[-1] and cap_notified`) is exact.

The roads named in the task:
- **A corrected grade that brings back an older hold:** a hit withdrawn later in the same look (a request whose snapshot differs) lowers `last_hit_ordinal`. The streak rises and a new row is written, because the flag was False. The new row is last and stands. The older one is told as ended, and that is true when it is sent.
- **Two streams:** the limits are global (`:537`, `_reason` `:760`), and the text names no stream. Nothing to break.
- **A charge counted by reconciliation behind the last row:** the flag is already True, so no row and no text. The standing text stays true.
- **A request refused after the last row was saved:** the hold stands and the flag stays True. True.
- The final state is read from disk under the claim (`:1127`). A row that was never saved sends nothing (R2 Limit 1 for the kill case).

Run: `test_two_caps_in_one_look` builds Beta's road: a kill after launch intent, then recovery, then the grade of draw 2 corrected to a hit, then draw 10. The result is two rows, `[3, 3]`, the flag True, one ended text and one asking text, and nothing more on rescan.

### 2. "a counted hit has ended this hold since. Nothing to do for this hold." Untrue on no road I found.

A hold can end without a counted hit: **the owner raises `max_streak` in the policy.** `_reason` checks `streak >= cap` with the cap of that look (`:760`), and the flag is not touched. Probe P3b showed it: the cap went from 3 to 5 after the hold, and draws 10 and 13 were approved with no hit.

This cannot make the sentence untrue:
- The "ended" wording is given only when the flag went False or a later row exists. Both need a counted hit (`:571`).
- The policy is read once per look (`:1155`), so the cap cannot change between two rows of one look.

What it does give is a second hold at the new cap (streak 5) with **no row and no text** (P3b: `notified True`, `texts 1`, then draw 16 refused `CAP_REACHED`). That is R2 Limit 5, already recorded.

The other roads:
- **A corrected draw** can only move the hold through a counted hit (it ends the hold) or a withdrawn hit (the streak rises).
- **A lost store:** `_state` raises (`:449-452`). At the start of the look this gives one log line and no text. At the end it gives one log line, through the outer handler (`:1136-1137`).

None of these gives a false "ended".

### 3. Error handling for each text

- **One failing text keeps no other back:** the per-row `try` (`:1131-1135`). Run: `[fails once]`, and planted fault 2 below.
- **Each fault gives one log line:** the test counts exactly 1 for "fails once" and 0 for "works".
- **The look's result, saved bytes and claim are as without a sender:** the sender runs in `finally`, after the body has saved. It returns nothing into the look. Beta R2 Q3 measured this byte for byte. I did not repeat it.
- **A sender raising something that is no `Exception`:** N1 below. The look's return is replaced by that exception. The state is saved, the claim is released (the next look ran: P1), and the text is lost for good.
- **A hanging sender:** N2 below. The installed `notify_telegram` is a `Popen` that does not wait (`agents/watcher_agent.py:151-160`), so in practice it does not hang.

### 4. The new test reaches the case by the real road, not by setting the flag. Both planted faults are caught.

`tests/test_watcher_trigger_approval.py:1064` drives the real `dispatch._scan_watcher_requests` → `process` → recovery → reconciliation → `_track` / `_charge`. Only the launch and the sender are stand-ins.

| Planted fault | Result | Log |
|---|---|---|
| P-1: `active = cap_notified` on every row | `test_two_caps_in_one_look[works]` and `[fails once]` both FAILED: the first text asks for action | `logs/plant1.log` |
| P-2: per-row `try` removed, so only the outer handler around the loop remains | `[fails once]` FAILED: one text only (`not enough values to unpack`) | `logs/plant2.log` |

The file was restored after each fault (sha `7260e71f…` checked again).

### 5. The owner's question: a temporary limitation, a duplicate function or an unnecessary performance restriction?

- **No duplicate:** no other code sends a cap text. The text reuses `notify_telegram`, `safe_text` and `watcher_run_name`.
- **No temporary limitation and no new gate:** the change in this round is about 8 program lines.
- **No performance restriction:** the cost is two reads of `state.json` per look and one `Popen` per new row, under the claim (R2 Limit 2).

## Findings

### G1 — GAP: two texts of one look can arrive in either order; the earlier one does not say that a newer hold follows

- **Where:** `agents/watcher_dispatch.py:978` and `agents/watcher_trigger_approval.py:1129-1133`.
- **Inputs:** Beta's road, which really happens: a recovery plus a corrected grade, with two rows in one look.
- **What happens:** two `notify_telegram` calls start two separate `cluster_notify.sh` processes. In the repo copy each one runs its own `curl` (`cluster_notify.sh:56-60`), with no lock and no queue, so the order of arrival is not fixed.
  - Both texts begin `[WATCHER][RETRAIN CAP] … 3 retrains in a row`. They carry no time or draw (on purpose: the tests check that there is no date).
  - If the ended text arrives second, the last thing the person reads is "a counted hit has ended this hold since. Nothing to do for this hold." It does not say which hold it means.
  - The asking text is still in the chat, so no action is lost. But the record the person reads last suggests the opposite of what stands.
- **How shown:** by reading. Arrival order is not measured: no network here, and the installed script is absent on this host.
- **Smallest correction (tried, `proposed_s953a.diff`, hunks 1 and 3):** hand `later=row is not rows[-1]` to the sender. When it is set, the ended text adds "A newer hold of this look follows in its own text." With that change, `test_watcher_trigger_approval` gives 256 passed (`logs/prop_twta.log`).

### N1 — NIT: a sender raising `KeyboardInterrupt` or `SystemExit` replaces the look's return

- **Where:** `agents/watcher_trigger_approval.py:1134` catches `Exception` only.
- **Inputs:** a stand-in sender that raises `KeyboardInterrupt` or `SystemExit` on the cap look (probe P1).
- **What happens:**
  - The scan raises instead of returning.
  - The state is already saved (1 `CAP_REACHED` row, 3 launches).
  - The claim is released: the next look ran and returned `ELIGIBLE` for draw 8.
  - The text is never sent again.
- **Why only a NIT:** the installed sender catches `Exception` and does not wait. Only a real Ctrl-C or a process exit, which stops WATCHER anyway, would come this way. Its lost text matches R2 Limit 1.
- **Shown:** by run (`logs/probes_pkg.log`).
- **Correction:** none proposed. Catching `BaseException` would swallow a real interrupt.

### N2 — NIT: a sender that hangs holds the claim

- **Where:** `agents/watcher_trigger_approval.py:1149`. `_cap_texts` runs inside `claim`.
- **What happens:** while the sender hangs, other callers get `CLAIM_BUSY` or 0.
- **Why only a NIT:** the installed sender is a `Popen` that does not wait. This is R2 Limit 2, already recorded.
- **Shown:** by reading.
- **Correction:** none in this round.

### Status, not a finding: a raised cap gives a silent second hold (R2 Limit 5)

- **Shown by run** (probe P3b, `logs/probe_p3b.log`):
  - Cap 3: the hold at draw 7 gives one text.
  - The policy is raised to cap 5: draws 10 and 13 are approved. At 13 the streak is 5 and the flag is still True.
  - No row, no text. Then draw 16 is refused `CAP_REACHED` with nothing sent.
- **If the owner wants it closed:** `proposed_s953a.diff` hunk 2 is a tried two-line change. It clears the flag whenever the streak is under the cap of the look, not only after a hit. Tried result: draw 13 writes a second row and a second text (`logs/prop_p3b.log`: `texts 2`), and the file still gives 256 passed.
  - It changes saved state (the flag) in that case. That is base behaviour, outside this round's scope, and the owner's call.
  - It keeps the "a counted hit has ended" sentence true, because the cap is fixed within a look.
- The `KeyError: 'launch'` in both P3b logs comes from my probe's printing of refused records, which have no launch field. It is not the package.

## What I ran and found right

- `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY CUDA_VISIBLE_DEVICES= … systemd-run --user --scope -p MemoryMax=4G -p MemorySwapMax=0 python -m pytest tests/test_watcher_trigger_approval.py` on the package tree: **256 passed** in 7.07 s (`logs/pkg_twta.log`). No red, so no base comparison was needed.
- Before running, I grepped the file for absolute paths and for dataset, pointer, ledger and seal paths. Every hit is a made-up name inside the test's `tmp_path`: the `rig` fixture `chdir`s there (`:22`), and the policy-path tests use `chapter_policy_paths`, which sits on `rig`. No file was refused for that reason.
- The two planted faults are caught (question 4).
- Probes P1 and P3b (`test_probe_s953a.py`, copied here) ran on made-up files in `tmp_path`, with the stand-in sender only.
- No real text was sent and `cluster_notify.sh` was never started. Every test replaced `notify_telegram` through the `rig` fixture. The installed script does not exist on this host anyway.
- One test process at a time, in the foreground, under 4 GB with no swap. Nothing was killed for memory.

## What I did not try

- Delivery order through the real Telegram script (no network, and the script is not installed here).
- `test_practice_loop_item54` and the other files: these run with the lead, as the task says. None of the forbidden files was run.
- The byte-for-byte comparison of saved bytes and return against a run with no sender. Beta R2 Q3 did it, and this round changed only the sender loop that runs after the save.

## Logs (in `logs/`)

| File | What |
|---|---|
| `pkg_twta.log` | the test file on the package: 256 passed |
| `plant1.log`, `plant2.log` | the planted faults, run with `-k cap` |
| `probes_pkg.log` | P1 and P3 on the package |
| `probe_p3b.log` | P3b on the package |
| `prop_twta.log` | the test file with `proposed_s953a.diff`: 256 passed |
| `prop_p3b.log` | P3b with the proposal |

The temporary trees in `/tmp/s953a_x` were removed at the end of the job.

`SHA256SUMS` covers every file in this folder.
