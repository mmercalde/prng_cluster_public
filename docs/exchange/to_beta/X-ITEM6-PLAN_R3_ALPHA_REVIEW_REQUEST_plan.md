# X-ITEM6-PLAN R3 - plan review: item 6, loop wiring v4 (answers Beta R2)

Sent by the Alpha lead 2026-11-30 12:41 PST. Drafted by agent s21d. Plan in the tree: `docs/drafts/item6_v1/PLAN_ITEM6_v4_20261130.md`. Owner yes to send the item 6 plan for review: 2026-11-30 11:21 PST. Owner answered Q1-Q11 at 12:23 (all Alpha recommendations; logs/e2e_session/OWNER_RULING_item6_questions_20261130.txt); Q12 is open.

The lead marked PLAN4 section 9 with the owner answers to Q1-Q11 before sending; PLAN4 sha256 at send: `505edbd767d77697506ad370a683fbe9967dace237a6eed957044604aa8a8fd8`.

Review class: **plan review** (no code). The code that follows is before-commit class (WATCHER and the launch path,
CLAUDE.md "Beta reviews") and comes back as its own request. Base: main `d1dfa3f`. Not binding: Beta is an
independent reviewer; Michael decides (CLAUDE.md opening; `AGENTS.md` §2).

Under review: **PLAN4** = `docs/drafts/item6_v1/PLAN_ITEM6_v4_20261130.md` (written in worktree
`/mnt/scratch/tfm_worktrees/sub/20261130-121556-s21d_item6planv4`; sha256 at draft time (superseded; see the send line above)
`d8f7d9a02dd1fc3731bd2411bc1bdc5df34fb24c8f5a35c587cdee481f1688db`). It replaces **PLAN3**
(`docs/drafts/item6_v1/PLAN_ITEM6_v3_20261130.md`, sha256 `3cd78782…957fc`) and answers your **BR2**
(`docs/exchange/from_beta/X-ITEM6-PLAN_R2_BETA_REVIEW.md`, sha256 `db38ad9b…9226`). `PLAN4:n` is a line of PLAN4.
Every code line number is main `d1dfa3f` unless it names another tree.

`RUL/` = `/home/michael/distributed_prng_analysis/logs/e2e_session/` (git-ignored). **KL**, **CL**: the K1+K2+K5 and
item 4c landing copies, not landed; names from them UNVERIFIED. **BASE6** = `d1dfa3f` + CL + KL (not yet a commit).

This is wiring. It is not a hit-rate result. TFM's hit rate against `k/1000` on unseen draws is not measured here;
item 7's walk-forward gate measures it.

## Prior record

### Searches run

PLAN4 §Prior record 1 (`PLAN4:53-86`): PLAN3's S1-S21 stand; added S22-S31, same scope `S` (catalog,
`TB_RULING_*`, `TB_RULING_REQUEST_*`, `PROPOSAL_*`, `CHAPTER_*`, `*_AUDIT.md`, TODO, BACKLOG, LEADS,
`docs/exchange/`), main tree so the untracked exchange files are included, each `/bin/grep -rlE`:
`cluster_progress`; `start_new_session|process group|orphan(ed)? child`; `audit.only mode|audit_only`;
`seal-k|seal_k`; `receipts?\.jsonl|receipt-backed|partial seal`; `workspace lock|exclusive claim|single.writer`;
`execution set|provisioning manifest.*(zero|no) nodes|offline`; `initial checkpoint|training_checkpoint`;
`escalated`; plus reads of the three documents your F1 named.

### Documents that decide, authorise, schedule or record the subject

PLAN3's list stands. Added in PLAN4 §Prior record 2 (`PLAN4:88-107`): your BR2; Step 1 search §2.4
(`docs/PROPOSAL_STEP1_SEARCH_RECORD_AND_RERUN_v1_1.md:203-220`); the architecture ruling and the loop overview
(RUL/`OWNER_RULING_architecture_reference_20261128.txt:1-3`; `docs/TFM_CONTINUOUS_LEARNING_LOOP_OVERVIEW_v1_0.md:102-110`);
S179 §2.1, the audit-only gate inside the request function (`docs/TB_RULING_S179_IMPLEMENTATION_AUTH.md:79-101`);
the 4c compare-failure, Observation Console and build-order rulings (RUL/`OWNER_RULING_item4c_compare_failure_20261130.txt`,
`OWNER_RULING_observation_console_20261130.txt`, `OWNER_RULING_outcome_log_before_item6_20261130.txt`).

### Labels

Every BR2 point is ALREADY RECORDED (in BR2). The designs that answer them are NEW (PLAN4 §Prior record 3,
`PLAN4:109-128`). Two items rest on recorded rules: audit-only at creation (S179 §2.1) and the Step 1 version
refusal (§2.4). **CHANGES A RULING: none.** One answer needs an owner scope choice: Chapter 13 flags inside item 6,
which overlap the general P2 fix. It is **new owner Q12**, not a decision.

### Not searched

The host outside the paths named; ser8 archives; the private repository; project files outside the repo. KL and CL
were read as file copies. Your two BR2 probes were **not re-run**; the source lines they rest on were read
(PLAN4 F43-F45, `PLAN4:185-187`).

## Point-by-point

Status: **ADOPTED** (your ask, as asked) · **ADOPTED, OWNER Q** (adopted; one choice inside it is an open owner
question) · **PARTIAL** (part adopted, the rest says why) · **RECORDED** (fact or scope note, no design change).

| BR2 point | Your ask | What changed in PLAN4 (anchors) | Status |
|---|---|---|---|
| F1a Step 1 search §2.4 governs L09, L28 | make the open search on the pinned version a fixture precondition of the success leg; add an open search on the wrong version beside the missing-search case | §Prior record 2 (`PLAN4:101`); F54 (`PLAN4:196`); new §3.2a (`PLAN4:281-294`): the loop pins a new version each cycle, so Step 1 runs only on a search opened on this cycle's version, else refuses (ruled behaviour); L09 three legs through the normal entry (`PLAN4:697`) | ADOPTED |
| F1b architecture ruling, overview | cite them; they inform owner Q1, Q2 | §Prior record 2 (`PLAN4:102`); §9 Q1 carries the §3.2a fact (`PLAN4:800-803`) | ADOPTED |
| Q1a decision is the reference | durable decision is the reference for the approved step list and request digest | `decision.json` written at DECIDED (`PLAN4:263-270`); `pending.json` carries `decision_sha256`, its steps must equal the decision's; `--approve-loop` recomputes and compares (`PLAN4:386-404`); L37 (`PLAN4:726`) | ADOPTED |
| Q1b boundaries you named | rules after `c13_result.json`/before DECIDED; after `pending.json`/before WAITING; after REJECTED/before `[6]`; after terminal `approval.json`/before cycle update | §3.7d rows marked **v4** (`PLAN4:460-483`); L45 (a)-(e) (`PLAN4:734`) | ADOPTED |
| Q1c reconcile before refusing | preflight reconciles stale RUNNING and terminal approval records before refusing a waiting cycle | §3.2 preflight order (`PLAN4:247-253`); §3.7d "Reconciliation runs before any refusal" (`PLAN4:462-463`); L45 (f) | ADOPTED |
| Q1d one exclusive claim | loop, approve and reject cannot both pass the check | §3.7a non-blocking `flock` held for the process life, `WORKSPACE_BUSY` exit 2 (`PLAN4:421-428`); L44 (`PLAN4:733`). `close_fds` on every launch path UNVERIFIED, checked by L44 | ADOPTED |
| Q1e dead pid ≠ stopped child | gate recovery with a child still alive after its parent is killed | §3.7b: intent line before `Popen`, pid/pgid/start time after; alive by `/proc` start time or `killpg(pgid,0)`; unknown if intent without pid; `/proc/*/cwd` backstop; refuse, never kill (`PLAN4:430-441`); L43 (`PLAN4:732`) | ADOPTED |
| Q1f receipt-backed recovery | classify by receipt-backed records per producer version, target and arm; L31 cuts before receipts and with some receipts; stop on partial unless a retry keeps the first durable record | §3.7c table `SEALED` / `UNSEALED` / `PARTIAL_SEAL`; partial stops, no retry in v1, with the reason (F46) (`PLAN4:443-458`); L31 (d), (e) (`PLAN4:720`) | ADOPTED |
| Q1g abstained recovery | keep abstention status and receipt refs | §3.3 ABSTAINED receipt-backed (`PLAN4:321-325`); §3.7c `SEALED_ABSTAINED`; §3.7d `COMPLETE_ABSTAINED_RECOVERED`; L31 (f), L27 (`PLAN4:716`) | ADOPTED |
| Q1h `APPROVAL_STALE` next cycle | say what the next cycle expects and how it advances without a seal ref | `expected_seal` kinds incl. `none, approval_stale:<cycle>` (`PLAN4:219`); §3.3 case (c) (`PLAN4:307-315`); §3.6 table row (`PLAN4:411`); L46 (`PLAN4:735`), runs only if Michael takes the Q8 recommendation | ADOPTED, OWNER Q8 (unchanged; fact added `PLAN4:816-819`) |
| Q2a list encoding | loop-scoped list encoding; validate effective `seal_k` for uniqueness, range and primary membership before grading | §3.1a: `run_step(..., _loop=)`, `LOOP_LIST_KEYS = {"seal_k"}`, emitted as `--seal-k 20 50`; encoder unchanged elsewhere; validation against **effective** `pool_size` (`PLAN4:230-242`); F43, F44; L32 (`PLAN4:721`) | ADOPTED |
| Q2b L17 through the real launcher | run L17 through the actual launcher with a `pool_size` that supports both arms | L17 normal entry, real Step 6 parser, `pool_size` ≥ 50; control = BASE6 one-token `parser.error` (`PLAN4:705`) | ADOPTED |
| Q2c selected due grade | check the primary due grade against the recorded seal ref: ledger line, record digest, due target, grading version | §3.3 reads `sealed.due_grade` (Chapter 13's selection, F47) and checks arm, `ledger_line`, `record_sha256`, `due_target`, `grading_version_id`, sha, plus the receipt `line_sha256` (`PLAN4:298-306`) | ADOPTED |
| Q2d L33 two lines | matching line alongside a different selected line | L33 (ii) (`PLAN4:722`) | ADOPTED |
| Q2e allowed `no_counted_grade` | genesis, bound abstention; keep actual state and reason (L24) | §3.3 cases (a) genesis, (b) bound abstain, (c) approval-stale; every other one `STOPPED grade_not_counted`; state and reason kept verbatim (`PLAN4:307-315`); L24 (`PLAN4:713`) | ADOPTED |
| Q2f successor rule, K3 | sufficient for v1 with Q10; K3 an interface | no change (§3.4) | RECORDED (owner Q10 unchanged) |
| Q3a no actionable request at any instant | audit mode at request creation, or route output where approval readers cannot consume it from the first write | v3's post-return move withdrawn (`PLAN4:350-353`); two default-off Chapter 13 flags write audit-only at creation, never `pending_approval.json` (`PLAN4:354-364`); follows S179 §2.1. Scope is owner **Q12** (`PLAN4:830-834`), recommend yes; cwd route as fallback (`PLAN4:365-368`) | ADOPTED, OWNER Q12 (new) |
| Q3b `escalated` | handle it | F48; allowed-outcome list treats `escalated` like `pending_approval` (`PLAN4:372-375`); L36 (iii) | ADOPTED |
| Q3c pin LLM | so L36 exercises the named trigger path | grade call always `--no-llm` (F50) (`PLAN4:369-371`); L35 checks the argv (`PLAN4:724`) | ADOPTED |
| Q3d gate at creation and after interruption; fixture sole source | L36 at creation and after an interruption, evidence kept | L36 (i) poller shows no `pending_approval.json` ever exists, (ii) kill after the audit write, (iii) escalate; evidence kept (`PLAN4:725`); L37 fixture sole source (`PLAN4:726`) | ADOPTED |
| Q4a reds rule | yes to BASE6 control + reached mutant | unchanged | RECORDED |
| Q4b L25 lists L08 not L09 | put L09 and L28 through the normal entry | L25 mutant list L07, L08, L09, L12, L22, L28 (`PLAN4:714`) | ADOPTED |
| Q4c fleet preflight | offline execution set or replace the fleet transport | §3.11 offline fleet by clone files, `ssh`/`scp` shims (`PLAN4:614-623`); L41 (`PLAN4:730`). Whether files alone make `execution_set` offline is UNVERIFIED; lane D probes it first and falls back to replacing the transport (`PLAN4:782`) | ADOPTED (method has one UNVERIFIED step) |
| Q4d L09 reaches Step 1 selection | both success and refusal legs | L09 three legs through `select_step1_search` (`PLAN4:697`) | ADOPTED |
| Q4e L28 claim | a stub shows forced dispatch and handoff; recompute needs the real Step 0 | L28 claim narrowed to dispatch and handoff; recompute not claimed (`PLAN4:717`; §10 `PLAN4:849`) | ADOPTED |
| Q4f L17 real parser; L27 receipt-backed | as named | L17 (`PLAN4:705`); L27 (`PLAN4:716`) | ADOPTED |
| Q5a launch confirms only effective changes | incl. suppressed flag; filtered offers stay unapplied after spawn | §3.10 "What a launch confirms" (`PLAN4:555-559`); N03 (`PLAN4:743`) | ADOPTED |
| Q5b N04 numeric sentinel | allowlisted numeric type and range, in an unapplied offer; `manifest_default` too; provenance is the distinction | §3.10 "Provenance, not the number" (`PLAN4:575-579`); N04 (`PLAN4:744`) | ADOPTED |
| Q5c retry ids | carry original batch ids across retry incl. lost ack; distinguish retry from a new child launch | `launch_id`, `batch_id`, ids fixed at build (`PLAN4:581-586`); N13 (`PLAN4:753`) | ADOPTED |
| Q5d N05/N12 refs | identical refs for complete rows; usable records for every offer; torn lines counted | §3.10 "Resubmission result" (`PLAN4:590-592`); N05, N12 (`PLAN4:745`, `:752`) | ADOPTED |
| Q6a L39 independent split | assert expected split and cutoff from the fixture; bytes children get; prior version expires; D+1 excluded | L39 (`PLAN4:728`); §3.8 rows through D, Step 3 both files, Step 5 training (`PLAN4:496-497`) | ADOPTED |
| Q6b survivor generation | record it with the histories | context field (`PLAN4:220`); §3.8 (`PLAN4:498-503`); F55; hit-rate effect left to item 7 | ADOPTED |
| Q6c mode choice | `pinned` exercises B2; `step1` as demonstration if Michael chooses | §3.8 (`PLAN4:504-505`) | ADOPTED, OWNER Q9 (unchanged; fact added `PLAN4:823-824`) |
| F2 progress file | own progress path; normal path in the isolation assertion | `WatcherConfig.progress_file`, default today's path (`PLAN4:609-613`); §4 row; L29 (`PLAN4:718`) | ADOPTED |
| F3 initial checkpoint | ordinary setup creates or imports a verified checkpoint; fixture uses the same; missing checkpoint gated | §3.9 `make_loop_workspace.py --import-checkpoint` (`PLAN4:519-526`); preflight `NO_TRAINING_CHECKPOINT`; L42 (`PLAN4:731`) | ADOPTED |

**Gate count.** PLAN3: 53. PLAN4: **60** = 47 loop (L01-L19, L20a, L20b, L21-L46) + 13 lane N (N01-N13)
(`PLAN4:755`). New: L41-L46, N13. Widened: L09, L17, L20a, L24, L25, L27-L29, L31-L33, L35-L37, L39, N03-N05, N12.

**Withdrawn from PLAN3.** The post-return move of `pending_approval.json` (§3.5); "a matching newly appended line" as
the grade check (§3.3); the claim that L28 shows Step 0 recomputing.

**Files that change scope.** `chapter_13_orchestrator.py` and `chapter_13_triggers.py` move from "not touched" to
"two default-off flags, only if owner Q12 = yes" (new lane G, `PLAN4:783`).

## Questions

Allowed answers: `NO OBJECTION` · `OBJECTION` (with `LIVE` or `THEORETICAL`) · `SUGGESTION` · `NEEDS EVIDENCE`.

Q1. **Approval and restart (your Q1).** Do the decision record (§3.6), the workspace claim (§3.7a), child liveness
(§3.7b), receipt-backed seal classes (§3.7c) and the per-boundary table (§3.7d), with L31, L43, L44, L45, L46,
close your Q1 objection? Is any boundary still without a rule?

Q2. **Identity (your Q2).** Do the loop-scoped `seal_k` encoding and validation (§3.1a), the selected-due-grade
check and the allowed `no_counted_grade` cases (§3.3), with L17, L24, L32, L33, close your Q2 objection?

Q3. **BOOTSTRAP (your Q3).** Does audit-only at creation (§3.5), with `--no-llm` pinned, `escalated` handled, and
L36 (i)-(iii), close your Q3 objection? If Michael answers Q12 "no", is the cwd fallback (§3.5) acceptable to you
as written?

Q4. **Gates (your Q4).** Does the offline-fleet design (§3.11, L41), with its one UNVERIFIED step and stated
fallback, isolate P0.5 well enough? Do L09, L25 and L28 now reach the branches they claim?

Q5. **N1 (your Q5).** Do `launch_id`, the fixed batch ids, the resubmission result, the provenance rule and N03-N05,
N12, N13 cover your Q5 suggestion?

Q6. **New in v4.** Do you see a defect in the §3.2a reading: in a loop that pins a new version each cycle, the
regime route's Step 1 refuses unless a search was opened on that cycle's version (§2.4)?

## Open owner questions (PLAN4 §9)

Q1-Q11 unchanged as questions. Q1, Q8 and Q9 carry added facts from BR2 (marked *v4 adds*). **New Q12:** may item 6
add two default-off Chapter 13 flags so the loop's requests are audit-only at creation (overlaps the general P2 fix)?
Recommend yes. **Open: 12.**
