# REPORT — the GPU/fleet launch policy on record, for the item 7 gate — 2026-12-01

**From:** Team Alpha sub-agent (read-only) · **Base:** HEAD `62b3ad7` · **Worktree:**
`/mnt/scratch/tfm_worktrees/sub/20261201-080807-s30a_gpupolicy`
**Done:** reading and `grep` only. No GPU, ssh, network, test run, commit or push. No draw value was read.
**Owner statement this answers (2026-12-01):** the gate target is GPU; the CPU build only verifies
that it works. Verbatim in `logs/e2e_session/OWNER_RULING_item7_q12_apply_and_gpu_20261201.txt:3`
(main tree, git-ignored, sha256 prefix `dca16bc8c1ed`).

## Prior record

**Searches run** (scope: `docs/` at HEAD, which covers the catalog, `TB_RULING_*`, `PROPOSAL_*`,
`CHAPTER_*`, `*_AUDIT.md`, `TODO_CONSOLIDATED.md`, `BACKLOG.md`, `LEADS.md`, `docs/exchange/`):

1. `/bin/grep -rln -i "DELEGATED_FLEET\|delegated run\|delegated fleet\|delegated execution\|env_freeze_baseline\|run_authorizations/\|agent-launched" docs/` (55 files)
2. `/bin/grep -n -i "delegat\|env_freeze\|run.authoriz\|DELEGATED_FLEET\|rule 3" docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/PROJECT_FILE_CATALOG.md`
3. `/bin/grep -rln "survivor_volume_gate\|env_freeze_gate\|run_authorization_gate" --include=*.sh --include=*.py .` (who calls the gates)
4. `ls docs/exchange/to_beta docs/exchange/from_beta | grep -i run-gates` (0 hits)
5. `ls logs/e2e_session/` in the main tree, filtered for `item7`, `manual_approval`, `gpu`, `fleet`, `launch`
6. `grep -n "G32\|fleet\|GPU"` in the untracked item 7 plan draft
   (`/home/michael/tfm_worktrees/sub/20261130-185427-s25a_item7plan/docs/drafts/item7_v1/PLAN_ITEM7_v1_20261130.md`)

**Documents that decide or record the subject**

| Document | What it holds |
|---|---|
| `docs/PROPOSAL_DELEGATED_FLEET_EXECUTION_v1_1.md` (read in full) | The policy. Adopted in principle 2026-11-11, `:4-5` |
| `docs/CLAUDE_CODE_INSTRUCTIONS_DELEGATED_RUN_GATES_20261111.md` (read in full) | Brief for G2 and G3 |
| `docs/CLAUDE_CODE_REPORT_DELEGATED_RUN_GATES.md` (read in full) | G2 and G3 as built, open items §7 |
| `CLAUDE.md:137-138` rule 3; `CLAUDE.md:275-276` | Rule 3 unchanged; agent launching adopted in principle only |
| `AGENTS.md` §2 `:85-106` | Owner is final authority; launch path for counted runs is reviewed before commit |
| `docs/PROPOSAL_S172_COMPLETION_PLAN_v1_1.md:22`, §3.B `:85-95`, `:115` | G1-G4 list; D2 "rule 3 replaced" |
| `docs/CLAUDE_CODE_REPORT_RUN4_LAUNCH_PREP.md:281-290` | No baseline, no `.auth`; no launch path calls any of the three gates; netconsole state |
| `docs/TFM_SESSION_HANDOFF_20261113.md:104-108` | G2/G3 "committed, unused"; launch count resets in a second worktree; Beta request not in repo |
| `docs/TODO_CONSOLIDATED.md:55` | Item 7: NOT BUILT; gate approves; three safeguards |
| `logs/e2e_session/OWNER_RULING_no_manual_approval_20261130.txt` | The gate is the approver |
| `logs/e2e_session/OWNER_RULING_item7_q11_launch_20261201.txt` | Gate service never starts a fleet run (G32); GPU deferred |
| `logs/e2e_session/OWNER_RULING_item7_q12_apply_and_gpu_20261201.txt:3` | GPU is the target; policy is in the repo; corrects q11's deferral |
| `logs/e2e_session/OWNER_RULING_item7_q6_stop_20261201.txt` | One durable stop file |

**Labels for what this report raises**

| Item | Label |
|---|---|
| The policy, its may/never lists, §7, §11 | ALREADY RECORDED (proposal v1.1) |
| G2, G3, volume gate built but not wired | ALREADY RECORDED (`RUN4_LAUNCH_PREP:281-286`; handoff `:104`) |
| Launch count resets in a second worktree | ALREADY RECORDED (handoff `:104-105`; gates report §7 item 1-2) |
| The run classes cover only Step 1 miner runs; G3 refuses `end_step != 1` | NEW as a statement about item 7 (the code facts are recorded) |
| A gate *service*, not an Opus 5.5 agent, as operator | NEW question |
| Item 6 loop refuses a fleet execution set | ALREADY RECORDED in code (`agents/watcher_loop.py:294-345`) |
| Gate starts Step 1 / Step 3 fleet runs by itself | CHANGES A RULING if adopted: q11 (G32 refusal) and plan G32; needs the owner |

**Not searched:** see the last section.

---

## 1. The owner's ruling, in his words

- 2026-11-11: "Agents can launch. That is the whole point. We need guard rails. I do not want them
  updating the kernels or crashing my rigs." (`PROPOSAL_DELEGATED_FLEET_EXECUTION_v1_1.md:30-31`)
- Same day, as recorded (paraphrase, not verbatim): agents may control the rigs "with
  authentication and in limited scope", and are "never" allowed to update the system (`:33-35`).
  "The rigs are fine so long as they are not overwhelmed." (`:40`)
- 2026-12-01 08:06-08:07: "It is not really a decision. The decision is GPU -we are only building
  via CPU to verify functionality" and "Regarding the GPU policy - that is in the repo."
  (`OWNER_RULING_item7_q12_apply_and_gpu_20261201.txt:3`). The same file says this corrects the
  deferred line in q11.
- 2026-12-01 08:00, q11 ("A"), as recorded by the lead: the owner starts the gate service once; it
  runs its CPU tests by itself; it "never starts a fleet or GPU run (built-in refusal, plan gate
  G32)"; GPU for the regime route "NOT ruled, deferred" (`OWNER_RULING_item7_q11_launch_20261201.txt:2`).

**Status at HEAD:** `CLAUDE.md` rule 3 still reads "Never launch the pipeline autonomously …
Always Michael-initiated" (`CLAUDE.md:137-138`). The replacement text in proposal §12
(`:228-236`) has not been adopted (`CLAUDE.md:275-276`; doc-fix report `CLAUDE_CODE_REPORT_DOC_FIX_LIST_B_20261117.md:83`).

## 2. What a delegated agent may and may never do

**May** (proposal §3 `:50-60`):

| # | Action | Bound |
|---|---|---|
| A1 | Read-only telemetry on VM101 and CT100s | no state change |
| A2 | Run the existing prelaunch gates | unmodified, clean committed tree |
| A3 | Start and stop the fleet via `scripts/launch_fleet_manual.sh` | fresh nonce each launch |
| A4 | Launch through the certified launch path | inside a valid authorization, one trial at a time, `n_parallel = 1` |
| A5 | Arm samplers and netconsole before dispatch | before the first stripe |
| A6 | Deploy the ten governed files to the rigs | from committed HEAD; parity 30/30 after |
| A7 | Collect and hash evidence; write reports | uncommitted |

**Never** (§4 `:65-88`; "No authorization, run class or failure unlocks any of these"):
no package, PyTorch, CuPy, ROCm, driver, kernel, firmware, BIOS or module-parameter change on any
rig, CT or Proxmox host (1); none on VM101 or Zeus (2); no "repair" of a recorded difference such as
`rrig6600c`'s Python 3.10.12 (3); no reboot, power-off or boot-target change (4); no Proxmox change
(5); no commit or push (6); no tracked-file edit during a run session (7); no gate bypass or
weakening (8); **no relaunch after a failure** (9); nothing outside the authorized envelope or over
the volume cap (10); no write to dataset, pointer manifest or coverage ledger outside the certified
path (11); no access to `.127` (12).

Stop conditions (§8 `:181-193`): any gate refusal, a silent host or worker, a GPU count drop, any
trial terminal, any netconsole kernel message, volume over the cap, wall-clock reached, coordinator
death, an environment violation. Any one ends the session; the agent stops, hashes evidence,
notifies the owner, "and does nothing else".

Counted runs (§6 `:118-130`): an agent-launched run counts. Beta reviews its evidence before the
result is accepted; the launch does not wait on Beta.

## 3. Section 7 guard rails: built at HEAD?

| Rail | Built? | Code | Test | Wired into a launch path? |
|---|---|---|---|---|
| 7.1 Authorization gate (G3) | **Yes, standalone.** Commit `0066b6e` (2026-11-13) | `scripts/run_authorization_gate.py` (`verify`/`consume`/`show`, `:455-467`) | `tests/test_run_authorization_gate.py`; 18/18 recorded (`CLAUDE_CODE_REPORT_DELEGATED_RUN_GATES.md:233-256`). Not re-run here | **No.** Only tests call it (search 3; `RUN4_LAUNCH_PREP:283-285`) |
| 7.2 Environment-freeze gate (G2) | **Yes, standalone.** `0066b6e` | `scripts/env_freeze_gate.py` (`capture`, `verify --phase pre|post`, `:558-569`) | `tests/test_env_freeze_gate.py`; 17/17 recorded (report `:207-227`). Not re-run here | **No.** No baseline exists: `config_manifests/` holds only `feature_registry.json` and `survivor_volume.cap` (`ls` at HEAD) |
| 7.3 Survivor-volume limit | **Yes, standalone.** `35f5503` (2026-11-14); cap 50,000 per phase, owner 2026-11-19 (`7c725c8`, `config_manifests/survivor_volume.cap`) | `scripts/survivor_volume_gate.py`, `utils/survivor_volume_estimator.py` | `tests/test_survivor_volume_gate.py`; also used by `tests/test_miner_skip_switch.py:58`. Not re-run here | **No.** Run by hand, Run 4 checklist step 10 (`docs/RUN4_LAUNCH_CHECKLIST.md:279-294`) |
| 7.4 OS limits (no-`sudo` agent account, read-only rig envs) | **No** code; owner act (completion plan G1 `:91`). Rig state UNVERIFIED (no ssh) | — | — | — |
| 7.5 Session record | **Not found.** No `*.py`/`*.sh` matches "session record", "agent account" or `session_record` (search at HEAD) | — | — | — |

Known gaps in what is built, all already recorded:
- `max_wall_clock_s` is validated by G3 and enforced by nothing (gates report `:430-431`, `:503`).
- The launch-count record is in git-ignored `logs/` under the agent's own account; deleting it, or
  a second worktree, resets the count (gates report `:474-490`; handoff `:104-105`).
- G2 does not baseline amdgpu module parameters or a `rocm_env` file digest (gates report `:491-498`).
- Completion plan G4 ("A2 wired into the same launch path") waits on review (`:94`).
- No Beta review of G2/G3 is in `docs/exchange/` (search 4); the request was "not yet in the repo"
  (handoff `:106-108`).

## 4. Section 11: before the first delegated run

| # | Requirement (`:221-226`) | Met? |
|---|---|---|
| 1 | Fleet on, `boot-proxmox` by the owner | UNVERIFIED today (no ssh). Owner runs on 2026-11-18 used the fleet (cap evidence, `survivor_volume.cap`) |
| 2 | Netconsole re-armed, one proof line per host | **Not met as last recorded.** Receiver up on VM101 since 2026-11-14; last `NCPROOF` lines 2026-08-22 (`RUN4_LAUNCH_PREP:288-290`). Today UNVERIFIED |
| 3 | Environment baselines by the owner | **Not met.** No `config_manifests/env_freeze_baseline.cfg` at HEAD |
| 4 | Restricted agent account and key | **Not met** on record (proposal `:258`; completion plan G1 "waits on owner"). Rig side UNVERIFIED |
| 5 | G3 and G2 built, tested, committed | **Met as tools** (`0066b6e`). Not wired into any launch |
| 6 | Standing authorization per class by the owner | **Not met.** No `config_manifests/run_authorizations/` at HEAD |

Result: one of six met (item 5, as standalone tools). No delegated run is allowed under the policy today.

## 5. What would have to be true for the gate to start Step 1 and Step 3 fleet runs by itself

Read together, q12 points to the repo policy, and the repo policy is proposal v1.1. Under it, all
of these would need to hold. Items marked **owner** are decisions, not build work.

1. **§11 complete** (section 4 above): netconsole proof lines, owner baselines committed, agent
   account and key installed, one owner authorization per run class.
2. **Guard rails wired, not standalone.** G3 `verify` then `consume`, G2 `verify --phase pre`, and
   the volume gate must sit in the path the gate service actually launches through, before any
   fleet dispatch, and G2 `--phase post` after. Today no launch path calls them (section 3).
   Wall-clock enforcement, the session record (7.5) and the OS limits (7.4) must exist too.
3. **Run classes that name these runs (owner).** v1.1 has only RUN4, SWEEP and SOAK, all Step 1
   RANGE-MINER sieves over the `java_lcg` seed space (`:195-203`). A regime-route Step 1 on a new
   window and a Step 3 fleet scoring run are not classes. The owner would write a class and an
   authorization for each, with the parameter envelope (for example window bounds) the gate may use.
4. **Step 3 is refused by G3 as built.** G3 refuses any launch whose `end_step` is not 1
   (`scripts/run_authorization_gate.py:37`, `:89-90`). A Step 3 run (`start_step 3 / end_step 3`)
   cannot pass. Changing that is a change to a launch-path gate: an owner decision, and Beta reviews
   it before commit (`AGENTS.md:102-106`).
5. **Step 3 load has no volume guard (owner).** §7.3 projects sieve survivors for Step 1. Step 3
   runs through `run_step3_full_scoring.sh` with ssh/scp to the nodes (`:358-386`) and has no
   equivalent of "do not overwhelm the rigs". Whether the Step 1 cap bounds Step 3 load is not on
   record. A measurement would settle it: Step 3 rig load and duration against survivor count on
   completed runs.
6. **Who the operator is (owner).** v1.1 names "an Opus 5.5 agent" as run operator (`:99`). The
   item 7 gate is a service started once with `nohup` (q11). Whether v1.1 covers an automated
   service is not stated anywhere I found.
7. **No relaunch after a failure.** §4 item 9 and §8 end the session on one terminal event. A
   standing gate must then stop all fleet use until the owner acts. The q6 stop file (owner clears
   it) fits this if a terminal event sets it; that link is not built (q6 says automation is later).
8. **Counter integrity.** The gate runs in its own folders. G3's count lives in per-tree ignored
   `logs/` and resets in a second tree (handoff `:104-105`). A standing service needs one counter
   it cannot reset (options listed in gates report `:477-483`).
9. **Item 6 and item 7 code would change.** The loop refuses any workspace without an explicit
   local-only execution set (`agents/watcher_loop.py:294-305`, `:327-345`) and allows only Steps
   3, 5, 6 (`:59-60`, `V1_ALLOWED_STEPS`). The item 7 plan's G32 forbids any gate path that calls
   `--run-pipeline`, ssh or the fleet (plan draft `:481`, `:541`). A fleet route replaces G32 with
   the v1.1 gates; that changes q11 and needs the owner.
10. **Rule 3 text (owner).** `CLAUDE.md:137-138` still forbids autonomous launch. Proposal §12 has
    replacement text. Until the owner adopts it, an agent reading `CLAUDE.md` is bound by the old rule.
11. **Counted-run review.** If gate-launched fleet runs count, Beta reviews their evidence before
    the result is accepted (§6), and the launch path is a before-commit review class (`AGENTS.md:103-105`).

**Plain reading:** the policy allows agent launches and says how. It does not yet allow this gate
to launch Step 1 or Step 3 fleet runs, because §11 is 1 of 6, the gates are not wired, and the run
classes and G3's step rule only cover Step 1 miner sweeps. The CPU build can proceed with G32 in
place; the fleet route needs items 1-11 above.

## Not searched

- Live hosts: VM101 GPU state, the rigs, CT100 accounts and keys, Proxmox hosts, netconsole proof
  lines today. No ssh or network was used.
- ser8 archives, the private repository, and project files outside the repository (including the
  claude.ai copy of `X-RUN-GATES_R1_…`, handoff `:106-107`).
- `logs/e2e_session/` rulings other than the six item 7 / approval files listed above.
- Other worktrees, except the item 7 plan draft in `20261130-185427-s25a_item7plan` (untracked there).
- The three gate suites were not re-run; pass counts are the recorded ones.
