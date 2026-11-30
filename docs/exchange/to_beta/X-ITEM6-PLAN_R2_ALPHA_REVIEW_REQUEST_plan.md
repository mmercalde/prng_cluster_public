# X-ITEM6-PLAN R2 - plan review: item 6, loop wiring v3 (answers Beta R1)

Sent by the Alpha lead 2026-11-30 12:01 PST. Drafted by agent s21c. The plan is in the tree at `docs/drafts/item6_v1/PLAN_ITEM6_v3_20261130.md`. Owner yes to send the item 6 plan for review: 2026-11-30 11:21 PST (logs/e2e_session/OWNER_RULING_land_auth_4c_outcomeK_20261130.txt). The owner questions in PLAN section 9 are still open.

Review class: **plan review** (no code). The code that follows is before-commit class (WATCHER and the launch path,
CLAUDE.md "Beta reviews") and comes back as its own request. Base: main `d1dfa3f`. Not binding: Beta is an
independent reviewer; Michael decides (CLAUDE.md opening; `AGENTS.md` §2).

Under review: **PLAN3** = `docs/drafts/item6_v1/PLAN_ITEM6_v3_20261130.md` (written in worktree
`/mnt/scratch/tfm_worktrees/sub/20261130-113356-s21c_item6planv3`; sha256 at draft time
`3cd7878223f7921813a46ca9ac193e8d297de6829b584917808c5e0e752957fc` (recompute at send if PLAN3 changes)). It replaces **V2** (`docs/drafts/item6_v1/PLAN_ITEM6_v2_20261130.md`, sha256 `dfa0f76a…95d8`)
and answers your **BR1** (`docs/exchange/from_beta/X-ITEM6-PLAN_R1_BETA_REVIEW.md`). Every line number is main
`d1dfa3f` unless it names another tree.

`RUL/` = `/home/michael/distributed_prng_analysis/logs/e2e_session/` (git-ignored). **KL** =
`/home/michael/tfm_worktrees/_land_outcomeK_v1`, **CL** = `/home/michael/tfm_worktrees/_land_item4c_v2`: landing copies,
not landed; names from them UNVERIFIED. **BASE6** = `d1dfa3f` + CL + KL (not yet a commit).

This is wiring. It is not a hit-rate result. TFM's hit rate against `k/1000` on unseen draws is not measured here;
item 7's walk-forward gate measures it.

## Prior record

### Searches run

PLAN3 §Prior record 1: V2's searches S1-S11 stand; added S12-S21 (scope `S` = catalog, `TB_RULING_*`,
`TB_RULING_REQUEST_*`, `PROPOSAL_*`, `CHAPTER_*`, `*_AUDIT.md`, TODO, BACKLOG, LEADS, `docs/exchange/`, each
`/bin/grep -rlE`): approval binding / context digest; dispatch demonstration; publication schema and
`predecessor_sha256`; WP-2/WP-3; lane 3 (LL-12..14, CD-17); BOOTSTRAP; record ids; Step 6 abstain / exit 3; the
main tree's untracked `docs/exchange/`; the KL and CL file copies.

### Documents that decide, authorise, schedule or record the subject

V2's list stands (R1 request §Prior record). Added in PLAN3 §Prior record 2: your BR1; the owner's R1 send and landing
authorisation (`OWNER_RULING_land_auth_4c_outcomeK_20261130.txt:1-3`); publication schema (`docs/DATASET_PUBLICATION_SCHEMA_v1.md:39-82`,
`:93-115`); WP-2, WP-3 (`docs/PROPOSAL_FINDINGS_20261113_RESOLUTION_v1_1.md:65-85`); BOOTSTRAP audit-only
(`docs/CHAPTER_13_AUDIT.md:188-192`; `docs/TB_RULING_S179_IMPLEMENTATION_AUTH.md:513-547`); selfplay authority
(`docs/CONTRACT_SELFPLAY_CHAPTER13_AUTHORITY_v1_0.md:15-26`); lane 3 in item 6 (`OWNER_RULING_item3_scope_20261127.txt:7`;
`docs/TODO_CONSOLIDATED.md:35`).

### Labels

Every BR1 point is ALREADY RECORDED (in BR1). The designs that answer them are NEW (PLAN3 §Prior record 3). Lane 3's
place is ALREADY RECORDED scope. **CHANGES A RULING: none.** Where an answer needs an owner choice it is an open
owner question (PLAN3 §9 Q8-Q11), not a decision.

### Not searched

The host outside the paths named; ser8 archives; the private repository; project files outside the repo. KL and CL
were read as file copies, not commits.

## Point-by-point

Status: **ADOPTED** (your ask, as asked) · **ADOPTED, OWNER Q** (adopted; one choice inside it is an open owner
question) · **PARTIAL** (part adopted, the rest says why) · **RECORDED** (scope note, no design change).

| BR1 point | Your ask | What changed in PLAN3 | Status |
|---|---|---|---|
| F1 prior record | add publication schema, WP-2, WP-3 | §Prior record 1 (S14, S15), 2; facts F40; §3.4 follows the schema; §7 P7 cites WP-3 | ADOPTED |
| F2 lane 3 | name lane 3 or say the plan is partial | §8 "Lane 3 is not in this plan": partial item 6 plan; lane 3 gets its own plan; item 6 not closed until it lands; promotion stays with walk-forward + human | RECORDED |
| Q1a bound approval | bind to request id, cycle id, step list, stored context digest; reload and verify in the approval process | §3.6: `pending.json` binding; `--approve-loop`/`--reject-loop` in a fresh process check cwd, context sha, ids, steps, `WAITING_APPROVAL`; gate L30 | ADOPTED |
| Q1b loop requests off bare `--approve` | keep loop requests on the bound route | §3.5, §3.6: loop requests live only in `loop_runs/<id>/pending.json`; Chapter 13's file is moved out (audit-only); bare `--approve` and daemon poll untouched (§4 "Dropped", §5 "Not touched"); L30 | ADOPTED |
| Q1c terminal records | define success, rejection, failure | §3.6 table: `APPROVED_COMPLETE`, `REJECTED`, `APPROVAL_FAILED`, `APPROVAL_STALE`, `INTERRUPTED`; gate L40 | ADOPTED, OWNER Q8 (`APPROVAL_STALE`) |
| Q1d restart at each boundary | same draw after seal reuses completion and waits; crash after grade/seal before `cycle.json` has a recovery outcome | §3.7 table, one row per boundary; durable boundary files (temp, fsync, replace, dir fsync); gate L31 kills after grade, after seal, during approval, in fresh processes | ADOPTED, OWNER Q11 (grade without decision) |
| Q1e pointer advanced while waiting | gate it | §3.6 stale rule; L30 | ADOPTED, OWNER Q8 |
| Q1f one workspace | current and previous diagnostics, cooldown, approval and model state in one workspace | §3.11: cwd = isolated clone with a marker; all cwd-relative outputs stay there; K2 paths point into it; L29 | ADOPTED |
| Q1g histories (B2) | derive Step 3/5 histories from the pinned dataset and cutoff, or say it stays a dispatch demonstration | §3.8: `--loop-histories pinned` (derived with Step 1's split function, sha in context, bytes asserted) or `step1` (labelled `DISPATCH_DEMONSTRATION`); L39 | ADOPTED, OWNER Q9 (which mode first) |
| Q2a primary arm | derive from `seal_k` or validate up front | §3.1: `--loop-primary-k`, arm = `step6_k{K}` (F29); refused before any call if not in `seal_k`; `--loop-arm-id` dropped; L17, L32 | ADOPTED |
| Q2b grade ties to the earlier seal | grade line and record digest match the intended seal for D; identity pinned to D's version; new seal carries D's version | §3.3: `expected_seal` from the previous `cycle.json`; grade line `record_sha256` and `grading_dataset_sha256` checked; read-back of the new seal's version id and sha; L33, L14 | ADOPTED |
| Q2c one resolved pointer | resolve once; that manifest for a uniquely named snapshot; install that freeze before grade or dispatch | §3.4: one read, bytes copied to `loop_snapshot_<cycle_id>.json` (fails the version grammar); freeze from it before grade; `p05_freeze_dataset` then returns it (F37); L19, L04 | ADOPTED |
| Q2d skip and correction | rule for a skipped draw or a correction with the same latest key | §3.4 successor rule: same lineage, `predecessor_sha256` = previous sha, latest key = previous target, else `STOPPED version_gap` / `lineage_correction`; L34 | ADOPTED, OWNER Q10 (stop vs walk the chain later) |
| Q2e K3 handoff | release bound to the graded candidate identity; dispatch learning only after release | §3.4 "K3 handoff" as an interface note for K3's plan; not built here | PARTIAL (K3 is its own build; recorded as its interface) |
| Q3a counted miss under BOOTSTRAP | audit-only, no actionable request, no retrain | §3.5: the loop moves Chapter 13's request to `c13_request_audit_only.json`, status `audit_only`, runs `[6]`; L36 through the real orchestrator | ADOPTED |
| Q3b approval via injected fixture | deliberately injected, isolated replay request bound to the cycle | §3.5: `--loop-replay-approval-fixture` (replay workspaces only); the loop creates `pending.json` with the binding, so it is bound at creation; L37 | ADOPTED |
| Q3c machine-readable result, stop on error | `error`, missing, malformed, identity mismatch stop before Step 6; `no_counted_grade` separate | §3.2 step 2, §3.3: `--once --json` parsed; rc 0 not trusted (F28); L35 | ADOPTED |
| Q3d preflight outstanding request | refuse to start or advance while one is pending or the cycle waits | §3.2 preflight; L20a, L20b | ADOPTED |
| Q4a strict 4c, 3 before 5 under on | keep; verify landed flag; read back binding before Step 5 | §3.9 "4c strict": argparse probe of landed Step 5, binding read-back; L22, L23 | ADOPTED |
| Q4b no-seal after strict failure | keep as proposal for owner Q5 | §9 Q5 unchanged | ADOPTED (owner Q5 stays open) |
| Q4c freshness reuse | reuse only if verified against this cycle's inputs and the route permits | §3.3: v1 never reuses; the loop forces every step of its list (F31); verified reuse is a later switch; L26 | ADOPTED (stricter: no reuse in v1) |
| Q4d resolved path and model identity | store scored path and model identity; check path, digest, rows; two same-named files fixture | §3.9 `training_checkpoint.json` (abs path, sha, rows, model, sidecar); L21, L38 | ADOPTED |
| Q4e P3 | carry forward; close for counted use | §3.9 last bullet; §7 P3: digest read-back in item 6, swap fix stays a precondition | ADOPTED |
| Q5a normal-entry replay | real WATCHER argv, filter, freshness, results, list approval; children stubbed at subprocess boundary | §6 normal-entry harness (clone, child scripts replaced, real subprocesses, fresh process per approval/restart); L25 runs L07/L08/L12/L22 mutants through it | ADOPTED |
| Q5b freshness cannot skip a seal | prove it | §3.3; L26 | ADOPTED |
| Q5c Step 6 exit 3 | durable `ABSTAINED` handled; genuine failure; no extra seal on restart | §3.3 abstain rule; §3.7 no second seal; L27 | ADOPTED |
| Q5d Step 0 recomputes | fresh same-identity output; `on` dispatches refresh and binds context, bounds, search identity to Step 1; cap switch independent, both paths | §3.3 forced steps; §4 `--regime-step0`; L28; L16 adds "independent of `--regime-step0`" | ADOPTED |
| Q5e reds against BASE6 | state the real comparison; controls stay; reached mutants prove red | §6 "Reds": two columns, BASE6 control and reached mutant; only the reached mutant proves red | ADOPTED |
| Q5f L15 order and K1 call | seal D+1 → K1 first-known D+1 → publication → grade; show K1 was called | L15: counting spy on K1; order from ledger order and file times; mutant = direct write (spy 0) | ADOPTED |
| Q5g L24 reversed | publication before known time, seal earlier than both, intake-order reason | L24 rewritten (F35, KL `pc:780-797`); control = known time older than publication counts | ADOPTED |
| Q5h isolation hashes | hash the normal checkout while replay runs; allow the clone's prediction output | L29 | ADOPTED |
| Q5i split L20 | startup stale request; request after startup on a no-counted-grade cycle | L20a, L20b | ADOPTED |
| Q5j add Q1, Q2, Q7-Q8 cases | restart/approval, arm mismatch, version gap, N1 audit cases | L30, L31, L32, L33, L34; N09-N12 | ADOPTED |
| Q6 preconditions | P1, P3, P5-P7 stay; replay isolation and P2 behaviour inside item 6; P4 separate with stop-on-error and reconcile | §7 table, new column "Item 6's part"; §3.5, §3.11; L29, L31, L35, L36 | ADOPTED |
| Q7a two observation points, correlated | per-key provenance; one record per offer | §3.10: point R in memory with `offer_id`, point A resolves, one write; N09 | ADOPTED |
| Q7b `old_value` | previous effective value; manifest baseline separate; back-to-default and suppressed true flag | §3.10 `old_value`, `manifest_default`; N06 | ADOPTED |
| Q7c `applied: true` only after child start | confirm start or a separate about-to-launch event | §3.10: rows written right after `Popen` returns (pid), `launch_failed` if it raises; N10. Still "at `run_step` after final params and filter" (ruling `:1`) | ADOPTED |
| Q7d blocked step, unknown disposition | safe offers with blocked reason, no argv digest; keep unknown until resolved | §3.10; N11; `unresolved` when never resolved | ADOPTED (owner Q7 still open; you agree with its recommendation) |
| Q7e typed allowlist | typed by parameter semantics; `value` and `old_value`; sanitize keys, paths, reasons; placeholder for unrecognised | §3.10 typed allowlist (`agents/watcher_applied_types.py`); paths as hashes; fixed reason enum; `<unlisted>` key; disposition kept apart | ADOPTED |
| Q7f N04 sentinels | sentinels through both hooks, old and new fields; absent from serialized record; approved settings still present | N04 rewritten | ADOPTED |
| Q8a stable ids, retry missing only | record ids; only missing rows under the same lock; return persisted refs under the lock | §3.10 crash safety; N05 (your 21/31 probe is the control) | ADOPTED |
| Q8b closed torn rows; concurrency gates | readers spot closed torn rows; competing append, kill in tail closure, full write before ack, next read | §3.10 reader rule; N05, N12 | ADOPTED |
| Q8c failures observational and surfaced | with run and attempt ids, outside loop mode too; bounded lock; reportable dir fsync | §3.10 bounded lock flag, own dir fsync that reports; `applied_record_error` in `run_step` result; N07 | ADOPTED |

**Gate count.** V2: 32 (L01-L24, N01-N08). PLAN3: **53** = 41 loop (L01-L19, L20a, L20b, L21-L40) + 12 lane N
(N01-N12).

**Dropped from V2.** `--loop-arm-id`; `--approve-steps range|list`; `--approve-record-retrain`; the
`agents/watcher_dispatch.py` change (PLAN3 §4 "Dropped").

## Questions

Allowed answers: `NO OBJECTION` · `OBJECTION` (with `LIVE` or `THEORETICAL`) · `SUGGESTION` · `NEEDS EVIDENCE`.

Q1. **Approval and restart (your Q1).** Do PLAN3 §3.6 (binding, terminal records) and §3.7 (one rule per durable
boundary), with gates L30, L31, L40, close your Q1 objection? Is any boundary missing a rule?

Q2. **Identity (your Q2).** Do `--loop-primary-k` (§3.1), the grade-to-seal check (§3.3), the one-read snapshot
(§3.4) and the successor rule (§3.4), with L17, L19, L32-L34, close your Q2 objection?

Q3. **BOOTSTRAP (your Q3).** Does moving Chapter 13's request to an audit-only record inside the loop workspace
(§3.5, L36) plus the fixture request bound at creation (L37) close your Q3 objection, with the general P2 fix left
as a precondition (§7)?

Q4. **Gates (your Q5).** Does the normal-entry harness (§6, L25) reach the paths you named for L07, L09, L12 and
L22? Is the two-column red rule (BASE6 control, reached mutant) right?

Q5. **N1 (your Q7, Q8).** Is writing the rows right after `Popen` (§3.10) inside the owner's "at `run_step`"
placement, in your reading? Are the typed allowlist and the retry-missing-only contract, with N04, N05, N09-N12,
enough to close Q7 and Q8?

Q6. **Histories (your Q1, B2).** Is deriving the Step 3/5 histories with Step 1's own split function (§3.8) the
derivation you meant? Owner Q9 asks which mode the first replay uses.

## Open owner questions (PLAN3 §9)

Q1-Q7 from V2 (Q7 now has your agreement). New: **Q8** approval after the pointer moved; **Q9** history mode for
the first replay; **Q10** version gap: stop or walk the chain; **Q11** grade without decision: stop or re-derive.
