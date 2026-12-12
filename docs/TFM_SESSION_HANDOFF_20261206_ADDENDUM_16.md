# TFM handoff 2026-12-06 07:30 PST (Addendum 16) — START HERE

This replaces Addendum 15 as the starting point. Addendum 15 holds the full night log; read it only for detail. Main is still **1637ebe**. Nothing has been committed or landed.

## 1. Where things stand
- **Run 1** (run06r1b, 2026-12-05) is done. Steps 0-5 passed; Step 6 refused because the holdout window was wrong (R1-6). The evidence is in `~/run06r1b_20261205/logs/run06/`.
- **Zeus crashed at about 23:08** (unclean, cause unknown). The record is `logs/e2e_session/CRASH_ZEUS_20261205.txt`. No saved data was lost. s109a, s109e and s109f were relaunched.
- **Rigs are OFF.** The GPU PSUs are switched by the owner.
- **Halt flag** `/tmp/agent_halt` is SET. It was restored at 02:45 after the crash wiped /tmp. **Owner rule 06:13: clearing it is now the lead's job.** Clear it right before run 2 launches and log the clear in `logs/e2e_session/`.
- All agent work is in `/mnt/scratch/tfm_worktrees/s109*` (= `~/tfm_worktrees`). Briefs are in `_briefs/`. Agents run on the subscription route with Opus.

## 2. Landing plan (owner types `land`; nothing lands without it)
**Land 1 — run-2 set.** It waits on **s109j** (R1-9, running), then one assembly agent with a short brief (two fresh clones, full suite list), then a short docs pass.

| Piece | Final folder | Fix rows |
|---|---|---|
| Step 5 holdout window | s109a (+ s109j on top) | R1-6, R1-9 |
| WATCHER set (owner lands watcher_agent.py and watcher_dispatch.py by hand) | s109m (= s109b+h+k+m) | R1-4, R1-5/B21, R1-7, R1-8 retries=0 |
| Preflight, cleanup, Step 2/3 copy re-check | s109f (on s109c) + item 4c 2-line set-aside | R1-1, R1-2, R1-3, F-1, F-3 |
| Cut script | s109g | P07a |
| Docs (TODO_CONSOLIDATED, LEADS L-16, changelogs, runbook, CT linger) | s109l (on s109d) | — |

Docs pass still owed:
- runbook run 2 lineage tag `run06r1`
- `CHAPTER_14_TRAINING_DIAGNOSTICS.md:1352/:1702` retries 2→0
- close B86 (no reboot)
- TODO rows for s109x's 4 MEDIUM findings (none HIGH; logged, not fixed before run 2), s109f Q2/Q3, the halt flag living in /tmp, and the watcher_agent / e2e_walk_forward merges

**The docs pass must also check every item in §5 against `docs/TODO_CONSOLIDATED.md`** (s109l's copy, 1688e05b…). Every open item gets a row or a status update, and the pass lists any it could not place. The owner said the selfplay work was lost once from the master list (2026-12-03 "the master to-do list is false"). That must not happen again.

**Land 2 — item 7 (walk-forward gate).**
- Final code: s109p (fix pass 3, root fix: every governed value comes from the committed file) plus **s109r** (A4-2d option (a), running).
- **s109s** is re-attacking fix pass 3 (running).
- Then a **short, focused Beta review** via `scripts/beta_relay.py` (owner 07:20), then land.
- Item 7 overlaps the land-1 set in `agents/watcher_agent.py` and `scripts/diagnostics/e2e_walk_forward.py`, so a merge is needed.
- The owner applies the final backup patch (v4 or later, in s109p/s109r) by hand.
- **08:16 status:**
  - **s109r DONE** ($3.63): A4-2d option (a) built, as a folder-wide seed (`agents/walk_forward_gate.py:1685-1797`) plus one state folder per committed config (`:1613-1628`, refusal STATE_FOLDER_NOT_CONFIGURED). The A4-2d xfail now passes. Two s109e tests were inverted because the ruling reverses them. New suite `test_walk_forward_gate_a42d_s109r.py` 7 tests. Report READY_ITEM7_A42D_20261206.md.
  - **s109s DONE** ($2.02) found **two HIGH findings with one root**: `governed_config(committed=False)` reloads any file the caller names and skips F5. A6-1: a sealed read under a named config leaves the slice OPEN. A6-2: a crashed try's masked verdict is published unmasked. Attack file `tests/attack6_item7/test_attack6.py`: 4 failed, 2 controls passed. attack5 12/12, attack4 2 failed (expected), attack3 8/8.
  - **s109t-item7-a6fix launched 08:16** (task 8c3f9db3bc6277d3, small brief): close the root, so every state-writing, verdict-publishing or sealed-reading entry point and every CLI mode runs F5 first. After it: the lead reruns attack3-6, then the short Beta request, then land 2.
- **08:55: s109t DONE** ($2.66). Item 7's final tree is **`/mnt/scratch/tfm_worktrees/s109t`**, with landing list `docs/drafts/item7_v1/fixt_s109t/landing_sha256.txt` (158 paths; the lead checked 158/158 OK).
  - The lead reran attack6 (6 passed) and attack5 (12 passed). s109t reports attack4 at 2 failed / 74 passed and attack3 at 8/8; blind 226 and core 28 are unchanged.
  - attack4 `test_A4_2d` stays red: it calibrates under a named n_min twin, which F5 refuses. The goal is blocked (s109n's adapted test). This is recorded as a test-shape issue.
  - Backup patch: `docs/drafts/item7_v1/fixpass3_s109p/R1_tfm_state_backup_gate_state_v4.patch` (owner applies it by hand after land 2).
- **Beta request sent 08:55** via `scripts/beta_relay.py`, run in the s109t tree. Request `docs/exchange/to_beta/X-ITEM7-LANE1_R1_ALPHA_REVIEW_REQUEST_gate_v3.md` (42 lines, sha 810c9059e67c9b98), 5 questions: root rule, A4-2d (a), backup v4, crash/reconcile, attack4 A4_2d. Relay log `~/beta_relay_item7_v3_20261206.log`. **Nobody writes to the s109t tree while the relay runs.** Act on the review per RELAY_PROTOCOL §2; only a LIVE objection holds the landing.

**09:12 status:**
- **s109j DONE** ($5.17). R1-9: each family is scored only from its own run (`meta_prediction_optimizer_anti_overfit.py`, final sha 0de79237…, on s109a's copy). New `tests/test_r19_score_carryover.py`: 17 passed, rerun by the lead; 10/10 mutants. The final set (17 files) is in `s109j/repo`.
- s109j questions:
  - Q1: four CMP gates in `test_ch14_diag_land_defaults.py` fail because they expect the old sidecar. **Lead decision:** change the gates; this is done in assembly.
  - Q2-Q5 go to TODO: other stale model files in a failed family's archive; NN result with no r2 key; Step 5 exit when every family fails; recording sidecar sha256s.
- **Beta R1 came back NEEDS EVIDENCE on all 5** only because the request lacked a `## Prior record` section (lead's omission). **R2 ALPHA_REPLY** with the prior record was sent 09:08 (`docs/exchange/to_beta/X-ITEM7-LANE1_R2_ALPHA_REPLY.md`, sha 475f6d9b…). Relay log: `~/beta_relay_item7_r2_20261206.log`.
- **Launched 09:12:**
  - **s109u-land1-assembly** (task 0b7f13897e889888): lays s109j, s109m, s109f(+c) and s109g's script on 1637ebe; merges overlaps (known: tests/test_item4c_history_binding.py); applies item 4c (a) and the s109j Q1 gate change; runs the two-clone proof with the full suite list. Report READY_LAND1_ASSEMBLY_20261206.md and land1_s109u/landing_sha256.txt.
  - **s109v-land1-docs** (task 50a8a8b947164386): runbook (run06r1 tag, run 2 0.50/0.50, halt flag owned by the lead), Chapter 14 retries 2→0, TODO checked against all of §5 (copy at `_briefs/ADDENDUM_16.md`), new changelog SESSION_CHANGELOG_20261206.md. Report READY_LAND1_DOCS_20261206.md.

**09:30 status:**
- **s109v DONE** ($3.40). Docs list `s109v/repo/docs/drafts/item7_v1/docs_s109v/landing_sha256.txt`, 9 files, lead checked 9/9 OK.
  - Runbook: run 2 tag run06r1 (:814, :824, :844); thresholds 0.50/0.50 (:154, :166, :1389, §8.3 :1440-1455); new §8.6 run-2 order (:1488-1497); halt flag owned by the lead (:1550, :1571).
  - Chapter 14 retries 0 (:1352, :1701-1704).
  - TODO_CONSOLIDATED: B86 closed, new rows B89-B105; every §5 item has a row (checklist in its report).
  - New SESSION_CHANGELOG_20261206.md.
  - Not yet in the docs: Beta R2's results (below). Add them at land 2.
- **Beta R2 on item 7** (`s109t/docs/exchange/from_beta/X-ITEM7-LANE1_R2_BETA_REVIEW.md`):
  - Q1 root rule: OBJECTION THEORETICAL, appended to docs/exchange/DEFERRED.md. Calibration reads unpinned real-arm pool bytes when an owner config names that input (now null); the `status()` helper takes the caller's slice map.
  - Q2 A4-2d (a): NO OBJECTION.
  - **Q3 backup v4: OBJECTION LIVE.** A TRY_ENDED append between enumeration and staging can put an open slice's raw verdict and skip count in the saved journal. Fix: stage the journal, head and mirror from one snapshot under the gate journal lock.
  - Q4 crash/reconcile: NO OBJECTION.
  - Q5 attack4 A4_2d: NO OBJECTION.
- **s109w-item7-backup-race launched 09:29** (task b81afb12fc13849d): backup patch v5 plus a race regression test. Then Beta R3 on Q3 only, then land 2.
- Running: s109u (land 1 assembly), s109w.
- **09:49: s109w DONE** ($1.83). Backup patch **v5**, `s109w/docs/drafts/item7_v1/fixw_s109w/R1_tfm_state_backup_gate_state_v5.patch`.
  - `gate_snapshot()` reads journal, head and requests.jsonl under the shared `.journal.lock`, and all copies are staged from that snapshot. If the lock is not taken within GATE_LOCK_WAIT 30 s, those files are withheld.
  - New race test, 5 passed (lead reran); attack6 6/6 (lead reran); attack3/5 and fixpass suites unchanged; mutants killed except the equivalent M4.
  - **Item 7's final tree is now `/mnt/scratch/tfm_worktrees/s109w`**: landing list `fixw_s109w/landing_sha256.txt`, 163 paths, lead checked 163/163 OK. The thread's R1/R2 files and DEFERRED.md/LEDGER.md were copied in from s109t.
- **Beta R3 sent 09:49** (Q3 only): `s109w/docs/exchange/to_beta/X-ITEM7-LANE1_R3_ALPHA_REPLY.md` (sha c8b2fdea4ebecc6c), relay log `~/beta_relay_item7_r3_20261206.log`. **Nobody writes to s109w while it runs.**
- **10:03:** Beta R3 gave NEEDS EVIDENCE again, on procedure only: R3's prior record had no author searches (AGENTS.md :56, :62). **Lesson: every request or reply must carry its own "Searches run" table.**
  - R4 reply with the searches was sent at 10:03: `s109w/docs/exchange/to_beta/X-ITEM7-LANE1_R4_ALPHA_REPLY.md`, sha 73af3e51e670d57a, log `~/beta_relay_item7_r4_20261206.log`.
- **10:18: Beta R4: 3' SUGGESTION (no objection). R2 Q3 is closed for the journal, final head files and the request mirror** (`s109w/docs/exchange/from_beta/X-ITEM7-LANE1_R4_BETA_REVIEW.md`).
  - The non-blocking suggestion: the staging loop can copy `journal.head.json.tmp.*` (the gate's temporary file before its rename). It carries the sha256 and seq of a new sealed line, falls outside the head filter, and verdict recovery from it is UNAVAILABLE.
  - Lead: record it as a TODO row (exclude `*.tmp.*` gate files from the backup). It does not hold land 2.
  - **Item 7 is ready for land 2.** Final tree: s109w (163 paths) plus the R3/R4 exchange files.
  - **Land 2 needs a short assembly on top of the landed land-1 commit**, because `agents/watcher_agent.py` and `scripts/diagnostics/e2e_walk_forward.py` overlap. Then the owner lands it and applies the v5 backup patch by hand.
- Owner asked whether a GPU would make the tests faster. Lead's answer: mostly no; the slowness was CPU oversubscription, double runs and the item 7 loop. Lead will time one Step 5 training test on CPU vs the 3080 Ti after land 1 (owner "ok"). From now on: at most 2 agents at a time, short briefs.

## 3. Run 2 (after land 1)
- Same cut and anchor 1434; **thresholds 0.50/0.50** (owner 06:21: "initial testing… very loose").
- P10 probe log: `logs/e2e_session/run2_probe_20261206.log`. It measured 0.40 (phase 3 326,344 → REFUSE), 0.50 (phase 3 34,480, phase 4 2,900 → PROCEED) and 0.55 (phase 3 2,696, phase 4 104).
- Steps: owner powers the GPU PSUs → rigs on + `boot-proxmox` → P02 (with the first real linger reading), P02b, P03 netconsole → new tree `run06r2_20261206` from the landed commit → P07-P11 → P10 and P12 need the owner's go → clear the halt flag → launch.

## 4. Owner rulings this morning (files in `logs/e2e_session/`)
- No reboot (23:50).
- Wait for s109j (06:04).
- Item 4c option (a) (06:08).
- s109p let finish (06:10).
- Halt flag is the lead's job (06:13).
- 3080 Ti for the probes (06:15).
- Run 2 at 0.50/0.50 (06:21).
- A4-2d option (a) (07:17).
- Item 7 Beta review before landing, short (07:20).

**Lessons the owner stated:** the night's agents were over-engineered. The item 7 loop went past his 22:10 ruling, and the briefs were too heavy. Keep briefs short and in scope. Run one suite per process (the U2 test double clashes). Use `~/venvs/torch` for tests (system python3 lacks pydantic and cupy).

## 5. EVERYTHING STILL OPEN — complete list; nothing is carried by "see older addendum"
**Owner questions (none block land 1):**
- **s109a (R1-6):**
  - the `--holdout-history` default: working directory, or declared in `agent_manifests/reinforcement.json`;
  - keep or drop `--holdout-draws`;
  - should Step 5 refuse when the holdout sha256 differs from Step 3's record (toward Beta N-3).
- **s109e item 7:**
  - Q1: keep `named_config_free_keys` = [] or free keys such as `description`;
  - Q2: refuse short calibration runs that use another seed;
  - Q3: should `apply` refuse a non-committed config (run_try already does since s109p);
  - Q4: give the vote child and the grader a dataset prefix.
- **s109p:** accept the changed stats test `test_s104a_F1_record_of_a_short_list_does_not_count` (it now asserts the refusal). The lead recommends yes; the owner was told at 07:18 with no objection.
- **s109h:** Q2 skip the Strategy Advisor under --no-llm; Q5 apply the 500-character output fix in `agents/watcher_dispatch.py` (the owner's file). The lead recommends yes to both.
- **s106a:** Q1 keep cross-check max blocks 16 and tolerance 1e-12; Q2 should G19's hard-coded 1e-12 read the setting.
- **s109f:** Q2 add an ssh ConnectTimeout to the preload and re-check; Q3 fix the manifests' `required_inputs` (reinforcement.json lists a file Step 5 does not read; Step 6's list is mode-dependent).
- **s109x MEDIUM (log as TODO, not fixed before run 2):**
  - F-A1: a hand-edited Step 5 sidecar can get past Step 6's leak guard;
  - F-B1: present but stale inputs pass the Step 2-5 checks;
  - F-B4: an unreadable node config skips the linger check;
  - F-W1: WATCHER fails open when preflight raises. This is recorded design; changing it is the owner's call.
  - Plus LOW F-B2, F-B3, F-B5, F-B6.
- **C15 landing guard (s103g):** 8 questions. Q1 is flags on at every landing; the agent recommends root-top-names plus nested objects.
- **Selfplay four families (s103m):** 4 questions:
  - D4 reversal: refuse the whole run, or trees win;
  - NN on GPU vs CPU until a 3080 Ti is assigned;
  - the 500-character limit in watcher_dispatch (same as s109h Q5);
  - stop when every family fails.
- **Selfplay open items (s103i plan; S149 fix first):** contract wording (E), Q3 release bound, Q5/Q6 for LL-12/LL-14.
- **Selfplay design questions owed to Beta** (owner 2026-12-04 17:18 "this is a design decision- needs to goto beta"):
  - RANGE-MINER as selfplay, as a separate script;
  - rigs for brute force, 3080 Tis for ML;
  - selfplay runs in TFM's idle time;
  - should RANGE-MINER be cloned to stay separate (open);
  - which host or card runs selfplay (owner decides later).
- **Storage:**
  - Google Drive rclone crypt for big backups (owner 2026-12-05 14:08): NOT set up; the owner signs in and picks the password.
  - SER8 `~/tfm_offsite` and Zeus `tfm-only-copy-20261204` move to Drive, then local removal after verification, asking first.
- **CLAUDE.md §3 boot text** (s107d report §4): owner edit, not done.

**Lead's own owed items:**
- Ruling-record files not yet written:
  - the 2026-12-05 14:08 Google Drive decision;
  - the 2026-11-28 boot ruling ("Proxmox first on all rigs and Zeus, CT100 start at boot"; exact words not on file).
- Re-hash run 1 evidence: `~/run06r1b_20261205/logs/run06/TODO_ROWS_PENDING_20261205.md` was rewritten after hashing.
- Reword the notifications.info switch description (s109h turned the switch on).
- `git worktree prune` (90 stale); C14 retire 11 branch worktrees; backup script skip-not-abort; B42 note to Beta; B43 mutant credit.
- Patch `~/bin/tfm_state_backup.sh` with item 7's final backup patch (owner by hand, after land 2).
- TODO rows owed in the final docs pass:
  - the halt flag in /tmp is wiped by a reboot and should be persistent;
  - the watcher_agent and e2e_walk_forward merges;
  - s109x findings;
  - s109f Q2/Q3;
  - the s109k note that old run trees keep their policy copy of 2.
- Scratch disk clean-up (B46) of finished agent folders, after landing. The owner's personal files are never touched.
- Telegram Web tab in VM101 Chrome was lost in the crash. Reopen it (Cluster chat only) before run 2.

**Carried facts and decisions:**
- Run 3 is decided after runs 1-2 (row B37). The lead can probe tighter pairs: 0.55 = 7/12, 0.60 = 8/12.
- Gate real-try data needs a later run whose window ends before slice A. OQ-4 is strict: training on any draw of A or B disqualifies that slice.
- The dataset ends 2026-02-26; the scraper 6-P2 is not built.
- Owner's order of work (2026-12-04 07:01): the three Step 0-6 runs → rig code sync and after-run rows → selfplay (LL-12, LL-14, then the item 7 gate).
- Netconsole must be re-armed after any host boot (P03). CT linger persists.
- Timetec SSD on Zeus: SMART media errors = 1. Watch it.
- Zeus crashed under full CPU load (VM101 load ~4× its vCPUs). Keep agents to about 3-4 and lanes low.

## 6. Agent costs overnight
About $100 in total, all subscription route. Done: s109a/b/c/d/e/f/g/h/i/k/l/m/n/p/x/y/z. Running at 07:30: s109j, s109r, s109s.
