# X-M1-ITEM47 · R1 · Beta before-commit review · 2026-12-24 PST

## Prior record

**Finding 1 · ALREADY RECORDED · NEEDS EVIDENCE on which conditions survived the release.** The request omitted the governing v1.4a handoff and the December 23 ruling record. `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md:67,155` separates the existing power helper (47) from post-boot readiness (62) and reserves activation to Michael. See also `docs/TEAM_BETA_ALPHA_WORKFLOW_LAYOUT_v1_4a_20261223.md:240`.

In `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:6356–6363,6373–6381`, Michael asks for autonomous power control, boot-time host work and Telegram notices. **The advisor** specifies revocation by setting and stop file, LAN only, no switch if notice fails, and a check for CT100 and armed logging. Lines 6323–6328 narrow the host installation work. The later hold is at 5975,5987. I accept the request's December 24 code-and-tests scope for this review. The full 11:51 AM replacement conditions are **UNAVAILABLE** here. `i47/READY_l107a.md:163,169` summarizes them and acknowledges best-effort messaging. Cite the later block alongside the disposition so Michael can see which earlier conditions it replaced. I infer no new gate or authority to operate hardware.

I repeated the nine searches in request lines 5–17 on the review base, excluding this request. Counts match in order (0, 1, 4, 0, 0, 0, 3 and 5, 18). I also searched the rulings, strategies, runbooks, TODO, TB rulings, proposals, chapter audits, exchanges and drafts for item 47, Tuya, halt handling, conflicting or newer outlet readings and helper deadlines. I checked `CLAUDE.md:43–75`, `docs/TODO_CONSOLIDATED.md:450,488` (B129, B170) and the cited probe, B109 and B129 reviews.

- **ALREADY RECORDED** — l113a G1, G3, G4 and N3, l098a's duplicate switch-code observation and READY's limits. Their dispositions below are review answers.
- **NEW** — Q2's ignored later status and finding 2's dispatch after expiry. **CHANGES A RULING** — none proposed.
- I did not search other machines, private project conversations, external helper files, credentials, ledgers or live run state.

## Review snapshot

Base and review clone HEAD both `35531b135e199c796aa21ee42aa4db2a6ee84354`. Reviewed `~/tfm_worktrees/i47-beta-r1-s813a-20261224`. Below, W is `agents/watcher_agent.py`, T is `tests/test_watcher_rig_power_m47.py`, P is `preflight_check.py`, and R is `docs/RIG_POWER_CONTROL_TUYA_REFERENCE.md`. Code lines refer to the patched clone unless marked base. Package records are relative to `docs/drafts/m1_item47_beta_r1_20261224/`.

`git status --porcelain` at read, main followed by the clone

```text
?? docs/exchange/to_beta/X-M1-ITEM47_R1_ALPHA_REVIEW_REQUEST_rig_power_on.md
```

```text
 M agents/watcher_agent.py
 M tests/fixtures/loop_replay/loop_harness.py
 M tests/test_attack_s467a_b143_b144.py
 M tests/test_why_report_flags.py
 M watcher_policies.json
?? docs/drafts/m1_item47_beta_r1_20261224/
?? tests/test_watcher_rig_power_m47.py
```

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1 · Recorded stop | NO OBJECTION | — |
| Q2 · Outlet and clear OFF | OBJECTION | LIVE — In a two-rig recovery WATCHER sends the second command even when the first command reports that the second outlet is now ON. |
| Q3 · Group interrupt | SUGGESTION | — |
| Q4 · Revocation during switching | OBJECTION | LIVE — Following the page's advice to turn the setting off can still leave a pending command able to energize a rig under maintenance. |
| Q5 · Shutdown mark | SUGGESTION | — |
| Q6 · What the recheck sees | NO OBJECTION | — |
| Q7 · Shipped behavior | NO OBJECTION | — |

**Disposition.** Q2 and Q4 hold my before-commit recommendation. Both require enabled operation. The package ships off with no time limit set (`watcher_policies.json:209–214`). Michael decides.

### Q1 · A new command and an outstanding command have different stop behavior

I found no additional path to **start** an `on` after an observed stop. W:2663–2668,2707–2722 checks before status, before each notice and again after it. A persistent halt during status, during the notice or between rigs prevented the next call. The configured probe checks both locations. The default uses the legacy location alone (`agents/safety/kill_switch.py:36–56,134–156`, `docs/WATCHER_HALT_RUNBOOK.md:5,11`). Before handler installation ordinary SIGTERM terminates the process and ordinary Ctrl-C interrupts it. The startup test injects during state loading **after** installation (W:5263–5272, T:772–795). Earlier startup coverage is reported in `attack/ATTACK_l113a.md:70–77`.

**An outlet can still change after the stop.** I delayed the fixture's first `on` by 0.7 s (T:40–55). At 0.053 s the temporary halt existed and both simulated outlets were OFF. At 0.754 s the first was ON, the second OFF, the step blocked. Only `status` and `on rig-6600` ran. The exposure extends through an outstanding helper call, including its own read and send (W:2677–2685,2720–2733, R:84). READY:151,160 covers the limits. Page point 12 should describe the outstanding call and the separate step-start race after W:2733.

### Q2 · The initial reading can be superseded

The three name/switch pairs agree with R:32–38 and `rig_profiles_config.json:28–58`. W:1261–1262,2699–2714 rejects an unmapped endpoint, a different switch on the target row and two rows naming that rig. I saw no wrong rig argument or Zeus command. Physical mapping is **UNAVAILABLE**. The parser counts rows by name only. A second name claiming the same switch can pass, as already noted in `attack/ATTACK_l098a.md:95` and reproduced with a contradictory `rig-6600c switch_4 ON` row. That malformed response is theoretical here.

**New two-rig case.** R:66–68 documents that `on` also returns status. My synthetic initial table had both A (`rig-6600`) and B (`rig-6600b`) OFF. A's reply confirmed switch 2 and included `rig-6600b switch_4 ON`. W:2722 discards those returned lines. WATCHER announced B was OFF and called `on rig-6600b`. With B replying `ON -> ON` and exit 0, it reported failure and blocked the step. With B's newer row showing `?` it also called B. W:2685–2697,2708–2725 uses the initial batch for every decision. READY:157 records a change between read and command. Here WATCHER **already had contradictory evidence** before making the next call.

Use the latest complete table for the next pending rig, or refresh status if necessary. Require a unique matching name and switch with clear OFF before announcing and sending. Test the two newer replies above and an unchanged OFF control. This narrows the race without claiming the read and switch are atomic.

### Q3 · Tell Michael what stopped and what remains unknown

I reproduced G1 with the mark set and a synthetic helper exit of −2 (W:2686–2696,2747–2755). Give a recorded stop precedence when formatting the error. Keep the helper exit as context. A child exit alone does not establish who stopped it.

> WATCHER received a stop request during power-on of rig-6600b. The step is blocked. No further switches will be sent in this step. The command was interrupted, so the outlet state is unknown. Verify it before working on the rig.

For interrupted `status`, say no switch was requested. Preserve the list of earlier confirmed changes. Outside daemon mode SIGTERM can end the process without a final notice (W:5236–5237,5269, l113a N3).

### Q4 · Turning off the setting is insufficient

I reproduced l113a G3(a) both during the first pre-switch notice and after A's confirmation. In both cases the remaining commands went out. Writing the temporary halt after A stopped B. W:1249–1256,2650–2652 reads mode once. W:2717–2725 never consults it again. Re-read the existing setting after each pre-switch notice, before the final stop check and attempt mark. Treat absent, unreadable or off as cancellation of pending switches. Test both moments. Correct READY:33 regardless of that change. **For hands-on work, isolate the power supplies physically.** Neither software control recalls a command already sent. R:24–26 distinguishes the supplies.

### Q5 · Keep both properties under test

The mark is sound for this daemon instance. It is set before fallible work, survives the startup rewrites and is never cleared or persisted (W:2643,2665,5176–5188,5223–5231,5282–5291). I made the handler's notification callback observe the mark and raise. It saw true. Two successive recovery entries on that instance then returned blocked without even calling status. These are small behavioral tests for F1 and F2 that I recommend retaining. The source comparison already pins placement (`tests/test_why_report_flags.py:798–820`). The mutation count at `attack/ATTACK_l113a.md:125–130` excludes source comparisons.

### Q6 · Only indirect evidence for CT100

| Rule 5 action (R:129) | Evidence from the repeated check |
|---|---|
| CT100 running | Under the default Proxmox profile, SSH executes `echo OK` at the configured container endpoint. A successful reply is indirect evidence. There is no host-side container status or identity check. |
| Netconsole re-armed | None. No check of kernel settings or a fresh received proof. |
| Telemetry service stopped | None. No service-state check. |

See `rig_profiles_config.json:8–9,28–58`, P:473–489,509–539,561–565,597–625,627–652 and W:2731–2735. GPU counts only warn. I injected a recheck exception and got a proceed result, as recorded in READY:159 and W:2636–2638. A passing return alone therefore cannot prove even SSH success. Q6 accepts reuse of preflight within item 47. Item 62 readiness remains unproven. The existing recorder proof is in `docs/RUNBOOK_NETCONSOLE_REARM.md:84–90,113–118`.

### Q7 · Equivalent decisions with additional work

I compared main and the clone on 28 synthetic cases, Steps 0–6 × reachable/unreachable × ordinary/replay, using the shipped policy in both. Through the preflight boundary (T:116–131,159–163), returns or continuation, stdout, log messages, notifications, helper calls and fixture file contents matched. **Policy opens were 0 versus 7** across the matrix. Timing is not identical by construction. I did not measure a latency bound. W:1265–1274,2608 updates memory after each completed check. W:2842–2845,2650–2652 adds the read on failed ordinary checks. The handler adds the assignment at W:5224.

The base lacks the section (`watcher_policies.json:207–209` on main). Removing it from the patched JSON leaves equal values. The harness changes HOME and sets PYTHONUSERBASE (`tests/fixtures/loop_replay/loop_harness.py:203–215`, T:583–600). Whole replay filesystem equivalence is **UNAVAILABLE**.

## Additional finding

**2 · NEW · SUGGESTION — An expired budget still starts a helper.** With a synthetic clock starting at 10, a four-second limit and a notice returning at 15, the subprocess stub received `on` with timeout 0.001. W:2671–2684 floors the timeout even when no time remains. This proves dispatch after expiry, not a physical switch. Check remaining time before dispatch and preserve the distinction between never sent and unconfirmed. T:613–623 tests a positive remainder. READY:160 covers a slow recheck, a different case.

**Status for finding 1.** With the sender stub raising on spawn, both synthetic commands still ran (W:138–157,2656–2661,2718–2722). Neither helper call requests `--lan-only` (W:2675–2681,2708,2722, R:83–85,109). T:994–998 explicitly accepts cloud confirmation. These are concrete differences from the December 23 advisor text to reconcile with the later scope.

## Evidence

I verified all 19 SHA-256 values in request lines 78–94, checked forward and reverse applicability without applying anything, and compared the WATCHER bytes after in-memory `_m47_undo` with main. Request SHA-256 `ea079b513ea480667751bd9d2591298adbddd74507ad2931561038c7d851ad2b`. Reviewed diff SHA-256 `19ee6ee7e091df9286d3ae068e5919845f2fc721d2f0df85c64b60b98d7e5f83`.

I activated `~/venvs/torch` and ran pytest from temporary storage with isolated HOME, GPU visibility off, bytecode and cache writes disabled. **146 passed** in T. **2 passed** for `tests/test_why_report_flags.py:2066–2070` and `tests/test_attack_s467a_b143_b144.py:226–242`. The independent checks above used stand-ins and temporary state. I read the earlier attacks. I did not rerun their mutation campaigns, the full round A suites or the full replay. No real helper, rig, outlet, message route, pipeline or worker was used.
