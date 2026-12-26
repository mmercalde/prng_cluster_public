# WATCHER POLICIES REFERENCE
## Complete Flag Documentation for `watcher_policies.json`

**Version:** 1.0.0  
**Date:** 2026-02-11 (Session 80)  
**Authoritative Source:** This document defines the canonical meaning of every policy flag.

---

## Quick Reference: Production vs Test Mode

```bash
# CHECK current state:
python3 -c "
import json
with open('watcher_policies.json') as f: p = json.load(f)
for k in ['test_mode','auto_approve_in_test_mode','skip_escalation_in_test_mode','approval_route']:
    print(f'  {k}: {p.get(k, \"NOT SET\")}')
"

# SET production mode:
python3 -c "
import json
with open('watcher_policies.json') as f: p = json.load(f)
p['test_mode'] = False
p['auto_approve_in_test_mode'] = False
p['skip_escalation_in_test_mode'] = False
p['approval_route'] = 'orchestrator'
with open('watcher_policies.json','w') as f: json.dump(p,f,indent=2)
print('Production mode set')
"

# SET test/soak mode:
python3 -c "
import json
with open('watcher_policies.json') as f: p = json.load(f)
p['test_mode'] = True
p['auto_approve_in_test_mode'] = True
p['skip_escalation_in_test_mode'] = True
p['approval_route'] = 'watcher'
with open('watcher_policies.json','w') as f: json.dump(p,f,indent=2)
print('Test/soak mode set')
"
```

---

## Flag Definitions

### `test_mode`
| | |
|---|---|
| **Type** | boolean |
| **Default** | `false` |
| **Production** | `false` |
| **Test/Soak** | `true` |
| **Purpose** | Master switch for test mode. Enables synthetic draw injection and allows other test-mode flags to take effect. |
| **When true** | Synthetic draws accepted. Safety gates relaxed. Delta rejection can be skipped. |
| **When false** | Only real draws accepted. All safety gates active. |
| **Set by** | Human operator only |
| **Read by** | `synthetic_draw_injector.py`, `chapter_13_acceptance.py`, `chapter_13_orchestrator.py`, `watcher_agent.py` |

---

### `auto_approve_in_test_mode`
| | |
|---|---|
| **Type** | boolean |
| **Default** | `false` |
| **Production** | `false` |
| **Test/Soak** | `true` |
| **Purpose** | When combined with `test_mode=true`, allows WATCHER daemon or orchestrator to auto-approve retrain proposals without human confirmation. |
| **Requires** | `test_mode = true` (both flags checked) |
| **When true + test_mode** | WATCHER auto-approves `pending_approval.json`. Orchestrator auto-executes (if `approval_route=orchestrator`). |
| **When false** | All approvals require human `--approve` CLI command. |
| **Set by** | Human operator only |
| **Read by** | `watcher_agent.py` (`_poll_pending_approval`), `chapter_13_orchestrator.py`, `chapter_13_acceptance.py` |

---

### `skip_escalation_in_test_mode`
| | |
|---|---|
| **Type** | boolean |
| **Default** | `false` |
| **Production** | `false` |
| **Test/Soak** | `true` |
| **Purpose** | Suppresses mandatory escalation in the acceptance engine during test mode. Without this, synthetic data (0% hit rate) always triggers escalation due to consecutive misses. |
| **Requires** | `test_mode = true` |
| **When true + test_mode** | Escalation reasons are cleared. Proposals proceed to accept/reject instead of escalate. |
| **When false** | Normal escalation logic applies. |
| **Set by** | Human operator only |
| **Read by** | `chapter_13_acceptance.py` |

---

### `approval_route`
| | |
|---|---|
| **Type** | string enum: `"orchestrator"` or `"watcher"` |
| **Default** | `"orchestrator"` |
| **Production** | `"orchestrator"` |
| **Test/Soak** | `"watcher"` |
| **Purpose** | Selects the existing route for accepted proposals. |
| **`"orchestrator"`** | Chapter 13 requests human approval when the v1 retrain approval requirement is on. The legacy synthetic outcome requires both test flags. |
| **`"watcher"`** | Chapter 13 creates the pending approval request for WATCHER to notify a person. The existing synthetic dispatch also requires both test flags. |
| **Invalid values** | Silently fall back to `"orchestrator"` (enum validation in orchestrator). |
| **Set by** | Human operator only |
| **Read by** | `chapter_13_orchestrator.py` |

The routing rules above describe the existing person-mode path. The retrain
approver setting below controls the alternative Chapter 13 approval path.

---

### `trigger_approver.retrain`

The registered values are `person` and `watcher`. The shipped setting is
`person`. A missing or invalid value logs an error and selects `person`.
This switch governs Chapter 13 retrain approval independently of `approval_route`.
An accepted production proposal routed to either consumer uses the selected approver.

- With `person`, Chapter 13 writes the existing pending approval file. Queue
  files for learning loops and full reruns wait. For manual approval, create
  a fresh Chapter 13 pending request. Selfplay uses its existing queue path.
- With `watcher`, only an actionable retrain for Steps 3, 5 and 6 is eligible.
  Chapter 13 writes it under `watcher_trigger_approvals/requests/`. WATCHER
  checks the immutable request against its receipt and the current final
  counted grade from the verified item 26 handoff. A legacy retrain in the
  pending slot blocks automatic approval. Set the switch to `person` before
  approving or rejecting that pending request through Chapter 13. An
  unapproved WATCHER request from a previous boot needs a fresh request.
- An accepted WAIT creates no WATCHER retrain request. A proposal sent for
  human review produces a WATCHER refusal. If proposal validation could not
  run, the request stays pending with a recorded notice and requires a fresh
  cycle with a completed check to become eligible. With `--no-llm`, WATCHER
  cannot approve these retrain requests. The one exception is the owner's of
  2026-12-25, 1:44 PM: in synthetic practice runs only, WATCHER may act on the
  loop's own request (`loop_trigger`) without a language model's check. Full search and Step 6-only triggers retain their
  existing human approval route.
- Unavailable grade authority, a stop, or a busy runner before approval leaves
  a pending decision. The next scan checks the same request against the
  current boot and verified grade.
- A retrain approval is recorded before launch. WATCHER checks the stop
  files at decision time, at dispatch and before each child. Refusals and cap
  escalations are recorded in the approval state and logged. On restart,
  a recorded child that has exited can be reconciled. An intent with unknown
  child identity blocks automatic retrains pending a person's review.

`trigger_approval_limits.max_streak` is initially **3**. It limits self-started
retrains in a streak without a distinct counted hit, including the ruled
refusal and second same-model rollback charges. A stop or busy machine that
prevents a retrain from training does not charge the streak. WATCHER records
one notice at the cap and continues to grade. `cooldown_graded_draws`, in the
same block, is initially **3** distinct final graded draws after durable
approval. The streak and cooldown cover the workspace across stream changes.
The verified grade feed must include every previously recorded counted draw.
A missing draw holds approval until complete, verified history is available.
Regrades update the disposition of the same draw. Late grades are inserted
by draw time, and only draws after the approval's draw advance cooldown.
`acceptance_rules.cooldown_runs` still governs the existing
orchestrator-run cooldown. Neither synthetic approval flag supplies
production authority.

Switch to `watcher` only with the owner's approval after item 26 and the
shared WATCHER launch reservation and manual-approval follow-on have landed,
sealed grading is live, and practice has demonstrated the refusals. Keep the
other B129 conditions in the activation record until the owner retires them.
The existing draw-history refresh gap means a retrain cannot yet learn
from the draw that fired it. Full rerun autonomy has its own activation.

---

### `synthetic_injection.enabled`
| | |
|---|---|
| **Type** | boolean (nested under `synthetic_injection`) |
| **Default** | `false` |
| **Production** | `false` |
| **Test/Soak** | `true` |
| **Purpose** | Allows synthetic draw injector to generate and append draws. |
| **Requires** | `test_mode = true` (injector checks both) |
| **Read by** | `synthetic_draw_injector.py` |

---

### `synthetic_injection.interval_seconds`
| | |
|---|---|
| **Type** | integer |
| **Default** | `120` |
| **Test/Soak** | `60` (faster cycles) |
| **Purpose** | Seconds between synthetic draw injections in daemon mode. |
| **Read by** | `synthetic_draw_injector.py --daemon` |

---

### `synthetic_injection.true_seed`
| | |
|---|---|
| **Type** | integer |
| **Default** | `12345` |
| **Purpose** | Known seed for synthetic PRNG. Allows convergence measurement. |
| **Read by** | `synthetic_draw_injector.py` |

---

## Common Configurations

### Production (Normal Operation)
```json
{
  "test_mode": false,
  "auto_approve_in_test_mode": false,
  "skip_escalation_in_test_mode": false,
  "approval_route": "orchestrator"
}
```
Human approves all retrain requests via `--approve`.

### Soak Test (Full Autonomy)
```json
{
  "test_mode": true,
  "auto_approve_in_test_mode": true,
  "skip_escalation_in_test_mode": true,
  "approval_route": "watcher"
}
```
Fully autonomous. WATCHER daemon handles all approvals.

### Soak Test (Orchestrator Route)
```json
{
  "test_mode": true,
  "auto_approve_in_test_mode": true,
  "skip_escalation_in_test_mode": true,
  "approval_route": "orchestrator"
}
```
Orchestrator auto-executes internally. WATCHER not involved.

### Manual Testing (Human Approval)
```json
{
  "test_mode": true,
  "auto_approve_in_test_mode": false,
  "skip_escalation_in_test_mode": true,
  "approval_route": "watcher"
}
```
Orchestrator creates `pending_approval.json`. Human runs `watcher_agent.py --approve`.

---

## Safety Invariants

1. **`test_mode=false` overrides everything** — No auto-approve, no synthetic injection, no escalation skip regardless of other flags.
2. **Auto-approve requires BOTH flags** — `test_mode=true` AND `auto_approve_in_test_mode=true`. Either one alone does nothing.
3. **`approval_route` is governance** — Determines execution authority, not approval logic.
4. **Invalid enum values fail safe** — Unknown `approval_route` values silently revert to `"orchestrator"`.
5. **WATCHER never mutates policies** — Only humans change `watcher_policies.json`.

---

*End of Policy Reference*
