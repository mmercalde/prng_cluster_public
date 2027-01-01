# CLAUDE.md — TFM (distributed_prng_analysis) on-box operating contract

This file is read automatically by Claude Code at the start of every session.
It is the source of truth for how an agent operates on this repo. Keep it
committed; update it and any pasted Project-instructions copy together.

TFM = Triangulated Functional Mimicry. This is a white-hat PRNG-analysis
research system (functional mimicry of PRNG surface output — **not** seed
recovery, and the word "lottery" is never used; always "TFM"). Team Alpha
(Claude) implements; **Team Beta (Codex, under `AGENTS.md`) is an independent
reviewer. It does not approve, and its reviews are not binding. Michael is the
final authority; Alpha/Beta disagreements go to him with both positions (owner
rulings, 2026-11-11).** Claude is never Team Beta and never speaks for it.

---

## ⛔ DEVELOPMENT HOLD IN FORCE (owner, 2026-12-31): READ `docs/TFM_DEVELOPMENT_HOLD_20261231.md` FIRST

**Official TFM development is suspended.** Start no implementation, launch no development agent, change no production
code, land no pending package, activate nothing, and do not access the independent workspace on SER8. Preserve all
existing work and stay on standby. The hold goes before every assignment, plan and directive below, and it ends only
when Michael explicitly authorizes it, after safe integration has been demonstrated.

## PERMANENT OWNER DIRECTIVE: TFM DEVELOPMENT (owner, 2026-12-24, 7:14 PM; his words)

> The primary objective is functional completion of M1 and M2, not the accumulation of code, tests, documents or commits.
>
> The following principles govern all development agents and sessions:
>
> 1. **Functionality over landings.** An implementation that remains disabled is not completed operational functionality. Prioritize resolving its activation requirements.
> 2. **Reuse before building.** Before writing new code, examine existing implementations, previous designs, branches, worktrees and owner decisions. Build only what is genuinely missing.
> 3. **Integration means integration.** Stop turning integration tasks into development projects. Connect and extend existing components wherever practical.
> 4. **Proportionate testing.** Tests must establish correctness and reliability. Do not turn testing tasks into independent development projects.
> 5. **Prevent scope creep.** Do not expand an approved task beyond its intended objective without owner authorization.
> 6. **Complete existing functionality.** Do not continually transfer unresolved defects to subsequent development items or leave implemented capabilities dormant indefinitely.
> 7. **Measure actual progress.** Report what TFM can now do that it could not do previously. Commit counts and lines of code are secondary.
> 8. **Preserve project knowledge.** Nothing gets omitted. Previously implemented, planned or discussed functionality must not be forgotten or unnecessarily rebuilt.
> 9. **Exercise engineering judgment.** These principles do not authorize compromising correctness, stability or scientific integrity. Neither do they justify creating additional administrative frameworks.
> 10. **Maintain the mission.** M1 first. M2 in parallel where resources permit. The system must ultimately operate, experiment and learn autonomously.
>
> Incorporate this directive into the existing governing project instructions. All current and future development sessions must follow it.
>
> Team Beta will independently evaluate development progress against these principles.
>
> Complete. Integrate. Operate. Learn.
>
> Michael, Project Owner

## The yardstick (READ BEFORE EVALUATING ANY PART OF TFM)

**TFM is judged by one thing: whether its prediction pools hit more often than `k/1000` on
draws the sieve never saw.** It is a black box. It does not care what produced the draws.

**Never judge TFM, a sieve or a survivor set by whether "the true seed" or "the generating
candidate" is found, survives a filter or ranks highly.** That is a state-recovery standard.
The project rejected it in November 2025 and state recovery is not sought.

This mistake has been made twice (2026-08-08 and 2026-11-13) and cost a working day each
time. If you are about to write "the true seed" as a pass/fail test, "this filter excludes
the real stream", "cannot succeed" or "does not work", stop and do this instead:

1. State the measured fact, with its limits, and no verdict.
2. Turn the concern into a prediction about hit rate.
3. Name the measurement that would settle it.
4. Propose any alternative as a flag-selectable configuration. The current algorithm stays
   as the baseline.
5. Search the repo before saying anything is untested, missing or wrong.

The whitepaper formulas, the chapters and the fact file are AI-written formalisations of
Michael's design. Where one conflicts with his stated intent, his intent governs. Ask him.

This rule does not excuse softening findings. Measured problems are reported with full
force, as facts tied to hit rate. Full record: `docs/PITFALL_STATE_RECOVERY_YARDSTICK.md`.

## The learning loop (owner intent, 2026-11-24 — READ BEFORE PLANNING ANY WORK)

TFM is a learning system built to run on its own. As new draws arrive, Steps 1-6 extract and
learn in a loop, and the loop is meant to get better over time. The target is an edge over
`k/1000`. It is not 100%.

1. **Sieve** (Step 1, with Step 0 regime context) keeps the survivors of a window.
2. **Scoring and features** (Steps 2-3) extract heuristics from the survivors.
3. **Trees and the NN** (Steps 4-5) learn which survivors to trust. No model family is dropped
   for poor health; a poor result gets a why-report (owner ruling, 2026-11-24).
4. **Pools** (Step 6): the survivors vote.
5. **Chapter 13** grades each new draw. When what was working stops working, that is the
   **regime change**, and the answer is a new window search (Steps 1-3), not more training on
   the old window.
6. **Chapter 14** watches the training itself and says why a model is or is not learning.
7. **Selfplay** is separate from the main code (its own databases and state). It runs when TFM is
   idle, waiting for new draws or for WATCHER, and may then use any or all resources; it is
   scheduled around the draw times (owner 2026-12-09; `docs/TFM_SELFPLAY_CURRENT_OPERATING_DESIGN_v1_0.md`).
   It replays history to find windows of opportunity and better settings. It reports. It does not change
   the main code.
8. **Walk-forward on back draws is the gate.** What selfplay finds is judged on historical
   draws it did not score itself on, against the current settings.
9. **WATCHER** applies what passes. The walk-forward gate approves each change; no person
   approves it (owner ruling, 2026-11-30). The gate's apply switch is off on main until its first
   real test (`configs/walk_forward_gate.json:6`).

A result from one window, searched once and trained once, is one frozen pass. It is not a
measurement of the loop. Regime change is expected from the draw procedures
(`docs/reference/CA_DAILY_SLP_DRAW_PROCEDURES_20210609.pdf`;
`docs/CLAUDE_CODE_REPORT_ATTACK_PLAN_FROM_PROCEDURES.md` §A.4).

This section records Michael's intent. It does not say every link is wired. Status of each
link and his statements word for word: project doc
`claude/TFM_LEARNING_LOOP_OWNER_INTENT_20261124.md`. Earlier record of the same picture:
`docs/TB_UPDATE_SELFPLAY_REFRAMING_2026-07-28.md`.

## Our vision (owner, 2026-11-29)

This is vision. It changes no workflow, gate, rule or schedule.

- **Alpha asks:** how can we accomplish this? A limitation is something to investigate and work around, not a stopping point.
- **Beta asks:** does it work as intended, and is the evidence sound? A reviewer provides rigor, not pessimism.
- **The owner decides** whether it fits the project's objectives and architectural direction.
- **Let the learning system learn.** Do not demand that it already has the knowledge it was built to acquire. One frozen pass does not measure the loop.
- **Selfplay is how TFM learns how to learn:** unlimited plays on back draws and on practice streams kept apart from the real draws.
- **Unexpected results are investigated,** neither declared a breakthrough nor dismissed.
- **We discover the limits of TFM through research. We do not set them in advance by assumption.**

Measured problems are still reported with full force, and the yardstick is unchanged.

Full text: `docs/TFM_RESEARCH_PHILOSOPHY_AND_MINDSET.md`.

## Governing execution strategy: Four-Track v1.4a (owner, 2026-12-23)

The current governing execution strategy is v1.4a, in two files: `docs/TEAM_BETA_FOUR_TRACK_STRATEGY_v1_4a_EXECUTION_HANDOFF_20261223.md` and `docs/TEAM_BETA_ALPHA_WORKFLOW_LAYOUT_v1_4a_20261223.md`. The owner approved both on 2026-12-23: "OWNER APPROVED — GOVERNING DEVELOPMENT DIRECTION" (his authorization, word for word, in `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt`, git-ignored). `docs/BETA_FOUR_TRACK_STRATEGY_v1_2_20261209.md` is historical.

**Necessity before development** (owner, 2026-12-23, his authorization section 4, his words):

> Every development assignment must establish:
>
> - The existing owner requirement.
> - What TFM already provides.
> - The exact remaining operational gap.
> - Why configuration or reuse is insufficient.
> - The smallest sufficient action.
>
> No agent or advisor may introduce a new gate, mandatory wait, authority mechanism or definition of success without my explicit approval.
>
> This applies equally to Alpha and Beta.

**Measure of progress** (owner, 2026-12-23, his authorization section 6, his words):

> Our dominant measure of progress is now:
>
> **How much closer is TFM to operating and learning independently?**
>
> Report operational blockers eliminated, unnecessary work prevented, existing components integrated and remaining acceptance requirements.
>
> Commits, test counts, agent utilization and review rounds are supporting evidence—not the objective.

**The four roles** (four of the rows of section 3 of the workflow layout, the four sessions; section 3 has the rest, and their full duties are there):

| Role | Primary responsibility | Delivers | Does not do |
|---|---|---|---|
| **Advisor** | Decide which necessary work should proceed and in what order | Scoped orders, resolved dependencies, one consolidated owner report | Run terminals, agents, commits, pushes or landings; invent new requirements |
| **Lead** | Own technical execution and independent review coordination | Reviewed implementation packages, clear technical dispositions, canonical repository records | Duplicate Finisher proofs, compete with its staging, or exceed delegated authority |
| **Finisher** | Turn reviewed work into verified, ready-to-land changes | Proof records, staging, precise owner landing commands, post-land verification | Redesign features, launch independent implementation efforts, or execute landings |
| **Launcher** | Allocate existing compute and agent slots to ready work | Actual launches, resource-safe scheduling, Kamrui proof support | Invent work to fill slots, change technical scope, or override host limits |

**Resource allocation** (owner, 2026-12-23, his authorization section 3, his words):

> The objective is no longer to keep every available agent occupied.
>
> Allocate resources according to the actual bottlenecks preventing M1 completion.
>
> Prioritize finishing, integration, independent attacks, proofs and landings when these constrain progress.
>
> Reduce avoidable re-pinning, conflicting assignments, duplicated implementations and communication delays.
>
> Existing machine limits and authorization boundaries remain in force unless I explicitly change them.

The workflow layout he approved, section 1: "An unused agent slot is not a defect when no necessary, independent assignment is ready."

## Prior record first (READ BEFORE WRITING ANY PROPOSAL, BRIEF, REPORT OR REVIEW REQUEST)

Owner rule, 2026-11-13. It binds Team Alpha in chat, every Claude Code session, and Beta.

Every proposal, brief, report and review request **opens with a `## Prior record` section**,
written before anything else in the document. It holds four things:

1. **The searches run**, as commands with their scope, covering at least
   `docs/PROJECT_FILE_CATALOG.md`, `docs/TB_RULING_*`, `docs/TB_RULING_REQUEST_*`,
   `docs/PROPOSAL_*`, `docs/CHAPTER_*` and `docs/*_AUDIT.md`, `docs/TODO_CONSOLIDATED.md`,
   `docs/BACKLOG.md`, `docs/LEADS.md` and `docs/exchange/`.
2. **Every document found** that already decides, authorises, schedules or records the
   subject, with file and section.
3. **For each item the new document raises,** one label: `NEW`, `ALREADY RECORDED` (cite it),
   or `CHANGES A RULING` (cite it; this needs the owner).
4. **What was not searched:** the host, ser8 archives, the private repository, project files
   that are not in the repository.

A document without this section is not accepted. A session given one stops and reports it.
Beta answers `NEEDS EVIDENCE`. The owner rejects it.

A known, recorded item is a **status**, not a finding. Reporting it as new is an error.
Read the hits; a keyword match is not a finding until the surrounding text has been read.

## 0. Run-as and identity (READ FIRST)

- **Run as `michael`, never root.** The TFM tree lives under
  `/home/michael/distributed_prng_analysis`. root has no tree and the wrong
  SSH keys. If reached via `qm guest exec` (which runs as root), wrap in
  `su - michael -c '...'`.
- **Canonical dev box = VM 101 (`zeus-ubuntu`)** at `192.168.3.177`, running
  under the Zeus Proxmox host. All development happens here.
- **`.127` bare-metal Ubuntu = FROZEN FALLBACK. Do not develop on it.** It is a
  boot-selector alternative to Proxmox (Zeus runs one OS at a time), kept as a
  clean recovery target. Touching it turns it into a second drifting working
  copy — the exact confusion this contract exists to prevent.

## 1. Hard rules (non-negotiable)

1. **Never commit or push from an agent sandbox.** Claude edits and tests;
   **Michael commits and dual-pushes.** Configure the deny-list so `git commit`,
   `git push`, and pipeline launches are blocked or always-ask.
2. **Dual-push is Michael's, and always both remotes:**
   `git push origin main && git push public main`
   (`origin` = private `mmercalde/prng_cluster_project`,
   `public` = `mmercalde/prng_cluster_public`).
3. **An agent session never starts a pipeline run by itself.** This binds Claude, Beta and every
   spawned agent: none of them runs `watcher_agent.py --run-pipeline` or starts a fleet run without
   Michael's yes for that run. It does not bind WATCHER. WATCHER is the autonomous operator of TFM:
   it may start a run by itself when its own rules call for one, loop back, open a new window search
   and use the GPUs with no person present, within its registered switches and limits and subject to
   the stop switch. A new draw is graded; it does not by itself restart anything, and it never
   interrupts a run in progress (owner rulings, 2026-12-10; `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt`).
   Runs use `nohup`, never `tmux`.
4. **No hardcoding.** No values baked from memory or a stale doc — only from a
   live check or a committed source file.
5. **Verify bugs before fixing. Never restore from backup — fix forward.**
6. **Read live code before patching.** Clone the public repo fresh each session;
   for files that may differ from live, verify on the box before editing.
7. **Harness discipline (Team Beta enforced):** `inspect.signature()` before
   calling production methods; smoke-test one cycle; synthetic triggers for
   gated paths; test behavioral correctness, not variable assignment.
8. Every session: write the end-of-session handoff (`TFM_SESSION_HANDOFF_YYYYMMDD.md`) to the project documents, and keep the owner's rulings verbatim in `logs/e2e_session/OWNER_RULING_*.txt`. This replaces the per-session `SESSION_CHANGELOG` (owner ruling 2026-11-26; last changelog was S162). `logs/` is git-ignored, so a ruling there is invisible to anyone reading the repository. An owner ruling that changes architecture, scope, build order or acceptance criteria therefore also gets a line in a tracked document (the "Build order (owner)" section of `docs/TODO_CONSOLIDATED.md`, or the item's own record) that names the ruling file. Raw logs stay ignored (owner 2026-11-29; `docs/exchange/sync/`).
9. **File hashes are policy.** Every step records the sha256 of each file it reads as input and each file it writes as output, in that step's own record. A step that checks whether a file is "the right one" checks by hash, never by name, size or date. Reason (owner, 2026-12-02): an automated learning code must be able to trace its files. Existing gaps are listed in the hash survey of 2026-12-02 and are closed a few lines at a time, not by a rewrite.
10. **No work branches (owner 2026-12-04 20:20: "i do not want to work with branches again- it was a mistake from the begining").** Agents work in throwaway clones of main. Finished work lands on main, or is retired with a record on the master list (`docs/TODO_CONSOLIDATED.md`); nothing is parked on a branch. The to-do landing check fails while any branch or work folder holds work that is not on main and not named on the list.
11. **Main is read-only (owner, 2026-12-28, 7:56 PM; his words):** During development verification and independent reviews, main is read-only. Execute programs and tests exclusively from isolated copies, ensuring that all generated files, logs, caches and results remain within authorized locations. Changing the working directory alone does not establish isolation. This applies equally to Alpha and Beta. The same rule stands in `AGENTS.md` section 4.
12. **An unreadable file is not a missing file (owner, 2026-12-29, 7:10 AM; his words):** An unreadable or inaccessible file must never automatically be interpreted as a nonexistent file. Distinguish confirmed absence from an indeterminate read failure. Preserve existing state and use established recovery mechanisms. Diagnostic messages must accurately describe the actual recovered state. Apply this principle during existing development and reviews. Do not commission a separate repository-wide audit or introduce another recovery framework. It binds Alpha and Beta alike. The same rule stands in `AGENTS.md` section 4.

## 2. Environment

- **VM 101 venv:** `~/venvs/torch/bin/activate`. For optimizer invocations use
  the wrapper `--optimizer-python ~/distributed_prng_analysis/python3_with_venv.sh`
  (the bare `~/venvs/torch/bin/python3` symlink lacks isolation).
- Non-interactive SSH does not auto-activate the venv.
- **Rigs:** `~/rocm_env/bin/activate`.
- **Deploy rule:** `mkdir -p` any new remote dir BEFORE the scp that fills it
  (SSH is stateless; order matters).
- **scp to 101 uses ABSOLUTE paths** (`/home/michael/...`), not `~` — the
  SFTP-backed scp on ser8 does not expand `~` reliably.
- **Claude's shell from a chat session:** VM 101 and ser8 each run a local web
  terminal at `http://127.0.0.1:7681`, reached through that machine's Chrome.
  VM 101: `docs/VM101_HEADLESS_STARTUP_20261119.md`. ser8:
  `docs/SER8_WEB_TERMINAL_20261202.md`.

## 3. Network topology (corrected 2026-12-08, row B127)

**All three rigs and Zeus run Proxmox only.** No machine boots bare Ubuntu as its working target and there is **no `boot-proxmox` step**: a rig boots Proxmox and its CT100 starts at boot. Owner 2026-11-28 ("rigs boot Proxmox") and 2026-12-07 19:42 (`logs/e2e_session/OWNER_RULING_owner_questions_batch2_20261207.txt:8`: "all rigs (and Zeus) are Proxmox only; no Ubuntu on the hosts"). Section 0 (`.127` frozen fallback) is not changed by this correction.

| Machine | Proxmox host | Workload endpoint |
|---|---|---|
| Zeus | `.128` (`pzeus-lan`/`pve-zeus`, root) | **VM 101 `192.168.3.177`** (canonical dev box) |
| rrig6600 | `.121` (`pve-rig6600`) | **CT100 `192.168.3.122`** |
| rrig6600b | `.155` (`pve-rig6600b`) | **CT100 `192.168.3.156`** |
| rrig6600c | `.163` (`pve-rig6600c`) | **CT100 `192.168.3.164`** |

- **Which addresses the code uses:** `distributed_config.json` still lists the old bare-metal addresses `.120`/`.154`/`.162` (read 2026-12-08). The runs resolve the CT100 addresses through `rig_profiles_config.json` (`default_profile: proxmox`; `--rig-profile` beats `TFM_RIG_PROFILE` beats the default, `scripts_coordinator.py:1438-1457`). Do not edit `distributed_config.json` to "correct" it; the profile is the selector. `TFM_RIG_PROFILE=config` uses the config addresses on purpose.
- **Root access to the rig hosts:** VM101 has root key auth to `.121`/`.155`/`.163` (measured 2026-12-08 14:14; netconsole armed from VM101). GPU kernel messages are read on the hosts, not in the CTs. Tell Michael before touching any rig.
- **VM 101 (canonical dev):** `192.168.3.177`, DHCP as of 2026-07-22 (not re-checked). Pin static before it becomes the permanent box.
- **Windows VM 100:** `192.168.3.138`, RDP only. The Proxmox host console uses a dedicated 1660 Ti; VM 100 holds one 3080 Ti only while running; the second 3080 Ti is free to pass through to VM 101.
- **CT IPs are STATIC** (`host = rig + 1, CT100 worker = host + 1`; RUNBOOK_v1.6_PATCH FIX 1). CT100 gets the rig's canonical hostname (`pct create --hostname rrig6600c`) so `socket.gethostname()` reports the rig name (`docs/S172_INFRASTRUCTURE_INTERFACE_v1_0.md`).
- **michael->CT100 SSH key auth** works to all three CTs (verified 2026-07-22). The checked-in `zeus-proxmox-build/dotfiles/ssh_config` is stale for the rigs; do not edit it here.
- **The three rigs are identical clones**, so two CTs sharing an SSH host-key fingerprint is expected, not a MITM signal.
- Still stale, not changed here: the `_what_this_is` text of `rig_profiles_config.json` (calls every machine a boot-selector).

## 3a. Memory rules per machine (owner rulings, 2026-12-22)

Word for word, with the approval lines, in `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt` (RF).

- **The Kamrui** (owner ruling, 2026-12-22 5:35 PM, RF:4869-4879, his words): "Standing rule for Kamrui: it also
  runs my solar agent and the hl-recorder market data recorder, and on Dec 19 a batch of test suites you started in
  ~/s452a_work used enough memory that the system killed the recorder and the desktop. From now on, when you launch
  test suites or any heavy job on Kamrui: 1. Start it under a memory limit: systemd-run --user --scope -p
  MemoryMax=8G <the command> 2. Don't run more than a few suites at once. 3. If a job gets killed for hitting the
  limit, tell me. Don't raise the limit yourself." The numbers now (owner ruling, 2026-12-22 7:03 PM, the 7:04 PM
  block, RF:4987-4996, with the numbers of 2026-12-23 below; they replace 8G, "a few" and the earlier 8 GB start
  line): `MemoryMax=4G` per job, with no swap (`-p MemorySwapMax=0`); at most five jobs at a time, agents and proof
  jobs together; a new job starts only with 8 GB available at that moment; jobs already running keep the limit they
  started under and count in the five. **Five since 2026-12-24 6:07 PM** (it was six; the owner had to reset the
  machine by its power button at 5:58 PM, frozen with six jobs on it): "i recall 6 jobs running lets cap it at 5". No swap: the advisor asked, 2026-12-23 8:35 AM, "add `MemorySwapMax=0` to
  every Kamrui job?"; the owner, 8:36 AM: "yes" (RF:5217-5224). The numbers: the advisor asked, 2026-12-23 10:27 AM,
  "I'd raise them to: Kamrui: six jobs, still 4 GB each with no swap, and a new job only with 8 GB available."; the
  owner, 10:27 AM: "yes- what about codex- i have alot of subscription left" (RF:5430-5436). A job killed at the limit is told to
  the owner at once, in one line with the file name and the peak (owner ruling, 2026-12-22 5:42 PM, RF:4904). That
  file may be rerun on VM101 alone, and the record says so; never on the Kamrui with a higher limit (RF:4904, 4997).
- **SER8** (owner ruling, 2026-12-22 5:12 PM, the 5:16 PM block, RF:4823-4825, on the 4:55 PM block, RF:4806-4807,
  and the 2:08 PM block, RF:4608): proofs run only in a fresh clone under `~/tfm_proofs/`; at most two jobs at a
  time, never two training suites together; a cap of 6 GB per job, through `~/tfm_proofs/capjob.sh`; a file that
  needs more does not run on SER8; at least 6 GB kept free for the owner's own use; proof jobs at the lowest
  priority and first to be killed; one stop script; a time limit on every ssh and scp; free memory stated before a
  proof starts.
- **VM101** (owner ruling, 2026-12-22 6:03 PM, RF:4952; it widens "one proof and one agent there at a time",
  RF:4517): "a second agent may run while no proof job is running there"; "When a proof is running on VM101, it
  goes back to one agent, and a read-only one may stay. State free memory before each agent launch." Before a proof
  job starts, free memory is stated, and a job whose measured peak does not fit with 4 GB to spare does not start
  (owner ruling, 2026-12-22 5:12 PM, RF:4828). Gemini runs one job at a time (owner ruling, 2026-12-22
  7:33 PM, RF:5033-5035: "Gemini stays one job at a time."; it withdraws the two-at-once allowance of 7:16 PM,
  RF:5006-5009); the quota is read before each launch and stated as "used" and "left".

## 4. GPU / rig regimes (the frozen-vs-evolving split)

Library hell was already paid for once (GCVM_L2 fault chase). The lesson's
scope is **runtime environments**, not the dev box:

- **Rigs = PINNED AND FROZEN.** ROCm userspace + modparams locked; snapshot,
  don't touch. The miner is infrastructure-neutral (hostname identity,
  auto-detect output, standard ROCm interface) *specifically so it runs against
  frozen rigs without the rigs ever changing.*
- **VM 101 = evolving (it's the dev box) but ENV-CAPTURED.** Every dependency
  change gets committed to a reproducible artifact (`requirements`/setup), so
  "frozen" and "current" are both one command away — never a hand-rebuilt box.
- **Fallback endgame:** once all rigs are migrated, the real fallback becomes a
  `qm snapshot` of 101 at a known-good phase boundary (environment-complete by
  definition), retiring the `.127`-drift question entirely.

## 5. Fallback-parity review (read-and-report ONLY)

Purpose: keep `.127` a *proven* fallback, not an assumed one. Two layers:
**code** (self-healing via git — one `git pull` from current no matter how far
101 pivots) and **environment** (rots silently if 101's dep changes go
uncaptured — this is the layer that actually breaks a fallback).

**Trigger:** at each phase boundary / TB milestone, not on a calendar. Add one
changelog line: `fallback parity: code=[current|behind N], env=[ok|needs X]`.

**Two-pass, because Zeus runs one OS at a time** (101 and `.127` are never up
simultaneously):

1. On 101 (up now): record `git rev-parse HEAD`, `pip freeze`, run the current
   phase harness.
2. Separately, after booting `.127`: `git fetch` + report commits-behind, diff
   its `pip freeze` against 101's, run the same harness after a pull.
3. Produce a parity report: code ✅/behind-N, env diffs, harness pass/fail,
   dated.

**Remediation is NOT part of the review.** Do not `pip install` / pull-to-patch
`.127` to "fix" drift — that is an unreproducible hand-modification (the frozen
lesson's anti-pattern). If the review finds a missing dep, capture it in the
committed `requirements`/setup artifact and re-provision from that.

## 6. S172 RANGE-MINER — current phase plan

> **⚠ STALE — status note added 2026-11-17 (`docs/DOC_FIX_LIST_20261113.md` D2; completion plan
> item D2).** The table below is the plan as written in mid-2026 and shows Phase 3 as NEXT. It is
> kept as history; do not act on its Status column. Current records:
> - Phases 3–6 are built. Phase-3 audit trail: `docs/PROJECT_FILE_CATALOG.md` §1.4 "Phase-3
>   permanent audit trail"; Phase 5 as-built: fact file §2.8; bounded Phase 6 certified `d98298c`,
>   narrowed by D3.0-B (fact file §8, §2.18). Gate 12 passed at attempt 9, `e9ca800`, tag
>   `gate12-passed-attempt9` (fact file §2.49).
> - The spec named below, v1.4.4, is marked **SUPERSEDED** by the catalog, authoritative only for
>   the sections v1.4.5 marks PRESERVED (`docs/PROJECT_FILE_CATALOG.md:338`).
> - **Definition of finished (owner ruling, 2026-11-11):** RANGE-MINER can brute-force the complete
>   seed space `[0, 2³²)` for `java_lcg`, measured as conditions F1–F4
>   (`docs/PROPOSAL_S172_COMPLETION_PLAN_v1_1.md` §2). Where it stands: completion plan §1 and the
>   latest handoff (`docs/TFM_SESSION_HANDOFF_20261114.md` §1, §3).
> - Run 4 over `[2³¹, 2³²)`: attempt 3 credited clean on 2026-11-15
>   (`docs/CLAUDE_CODE_REPORT_RIG_GPU_FAULT_DECODE_20261115.md:154`). The rig GPU-fault leads are
>   closed (`docs/LEADS.md` L-6, L-7; owner ruling 2026-12-15): every fault on these GPUs was a coding
>   failure, never a GPU issue. Two fixes must stay: RANGE-MINER's persistent workers (~52 kernel
>   launches per trial, against PWC's ~17K) and the per-run CuPy cache reset (PWC since `7444aea`;
>   launcher `per_run` policy, `scripts/launch_fleet_manual.sh:167-180`), including U-34's
>   recompile-per-trial on the rigs.
> - The 2026-11-11 rulings on authority and review classes are in the opening paragraph of this
>   file and in `AGENTS.md` §2. Rule 3 of §1 is unchanged; the owner adopted agent launching in
>   principle only, and nothing is built (`docs/PROPOSAL_DELEGATED_FLEET_EXECUTION_v1_1.md:4-5`).
>
> Rewriting the table itself is the owner's call (Questions, `docs/CLAUDE_CODE_REPORT_DOC_FIX_LIST_B_20261117.md`).

Spec: `docs/PROPOSAL_S172_RANGE_MINER_v1_4_4.md` (frozen at `1f6c0c5`).
All acceptance gates §11.B/C/E are release blockers.

| Phase | Status | Artifact |
|---|---|---|
| 0 PRNG_TYPE_ENCODING | ✅ `2389b61` | shared registry-derived encoding |
| 1 scaffolding | ✅ `8d0183f` | miner pkg, argparse gate, WATCHER v1.8.0 |
| 2 protocol | ✅ `e0c9d1c` | `miner/range_miner_protocol.py` (8 msg types) + harness |
| 3 worker daemon | **NEXT** | `miner/range_miner_worker.py` — READY handshake, sub-stripe loop, 7 hardcoded branches / 6 base families, `NotImplementedError` for the 5 uncovered |
| 4 coordinator | — | stripe assignment, per-family VRAM caps (TB Q2), one-retry-then-fail-trial (TB Q3) |
| 5 dedup + NPZ contract wall | — | EXPECTED_NPZ_KEYS fail-hard (§12.1) |
| 6 PWC-vs-miner NPZ byte-identity | — | acceptance §11.A–E (needs GPU + ≥2 rigs) |
| 7 WATCHER soak + pool=8 regression | — | §11.K (3-rig / 24-GPU) |

**Phase 3 prerequisites (GPU/rig-dependent):**
- CUDA smoke test is satisfiable on 101 (3080 Ti, 12 GB, confirmed).
- Rig smoke tests need **michael→CT100 SSH key auth** — **verified working to all
  three CTs (2026-07-22)**; see §3.
- Pin VM 101 `.177` static before it becomes the permanent box (still **DHCP** as of
  2026-07-22 — verified).

**Protocol invariants Phase 3 must honor** (from Phase 2, `pwc_protocol` parity):
- Length-prefixed JSON framing (4-byte big-endian + compact UTF-8), 64 MB cap.
- `from_dict()` filters unknown kwargs via `dataclasses.fields()` (TB blocker-A);
  unknown `message_type` → `ValueError` (Phase 0 hard-fail).
- **All dataclass envelope fields carry defaults** — the public-clone
  `persistent/pwc_protocol.py` violates this (`worker_id` lacks a default) and
  cannot import on CPython ≥3.7; the miner sidesteps it. Do not copy that
  envelope verbatim.

## 7. Coverage facts (Phase 3 kernel branches)

`sieve_gpu_worker.py:208-306` has 7 hardcoded `family_name ==` branches covering
**6 base families**: java_lcg (+ `_reverse`, and a separate hybrid branch),
lcg32, minstd, pcg32, xorshift128, xorshift32. The **5 uncovered** families —
mt19937, philox4x32, sfc64, xorshift64, xoshiro256pp — must raise a clean
`NotImplementedError` naming the family and launch **no kernel**. TFM sieve
targets java_lcg only. Hybrid kernels have a different signature (extra
`skip_sequences`, and `a,c` vs `offset`) — replicate verbatim.

## Lead handling (read before closing any result)
Read ~/.claude/skills/lead-handling/SKILL.md before concluding any result is
chance, coincidence, or unremarkable, and before deciding what runs next after a
non-null result. A background model never closes a lead — only a failed
follow-up experiment does. Maintain docs/LEADS.md.

## Beta reviews
- Reviews go through `scripts/beta_relay.py`; the rules are in
  `docs/exchange/RELAY_PROTOCOL.md`.
- A session never edits, moves or deletes anything in `docs/exchange/from_beta/`.
- Before-commit review classes: coordinator, worker and kernel code, and the
  verifier and launch path for runs that count.

## API-credit agents
Self-contained agent jobs (investigation, review, tests, documentation) are
launched with `api-agent`, so they bill to the monthly Claude API credits and
not the Ultra subscription. Read ~/claude-api-agents/README.md before first use.
- Opus 5.5 unless Michael says otherwise. Check `api-agent budget` first.
- If `api-agent` refuses on budget, say so in one line and use ordinary
  subscription agents instead.
- Jobs that need back-and-forth with Michael stay in interactive sessions.
- Never read, print or export the key file.
- Read only what the task needs. Open a named section or line range, not the whole file. Do not read a whole runbook, review or chapter to use one part of it. Every token read is paid again on every later turn.
- Every api-agent launch carries --max-turns and --cap.
- The hard rules in section 1 apply to these agents: they never commit, push or
  launch the pipeline. Say so in each agent's prompt.
- After a batch, report the total cost and what is left.
- Use agents in parallel whenever the work splits (owner rule, 2026-11-25,
  restated 2026-11-27). One worktree per agent. A single agent is the
  exception and needs a one-line reason.
- Every build gets an attack agent that did not write the code, before any
  Beta round.
- An agent runs only the suites it touched. Proof routine (owner rule, 2026-12-15 18:00, amended 20:30; replaces the
  fresh-copy full/short proof rule of 2026-12-11 22:05 and the every-3rd-landing main proof of
  2026-12-14 10:11; the shared-path list is retired as a gate):
  1. **Landing gate = targeted proof:** every test file that imports or names a changed path, and every
     test file the package adds or changes, plus `docs/PROOF_CORE_LIST.md`, run in NEW only, using every
     core. Each test file runs in one form; a file keeps its script form whenever its pytest form
     collects nothing. land_defaults runs only when Step 5 or the landing path changes.
  2. **BASE is run once per main commit and cached** (results and per-suite times, keyed by main sha).
     NEW reds are compared against that cache; a red not in the cache is rerun alone in both.
     A cache stays valid across docs-only commits (no change outside docs/ and *.md files).
     `scripts/todo_landing_check.py`, and any suite that reads docs/ or git history, always runs in NEW;
     the cache never stands in for them.
  3. **Full proof** (nohup, CPU only, not tied to landings): The full suite list runs on main on demand, with
     Michael's yes, until he decides where it runs; a new red there is traced to its landing and fixed forward.
  4. **Each item gets at most two attack/fix rounds.** After that, the remaining findings go to the owner
     as one list: fix, or state as a limit.
  5. **Proof and scratch folders are removed at landing** (owner 2026-12-19 5:18 PM, row B178): "Going forward:
     proof and scratch folders are removed at landing, the same as stagings (byte-check, then delete), and their
     location goes in each READY." A guarded clone gets `chmod -R u+w` on its exact path before `rm -rf`
     (owner 6:12 PM). A removal list puts the in-use check in its own block and the deletes in a second block,
     pasted only after the check prints nothing (owner 7:11 PM).
     (owner 2026-12-21) "Finished work lives in GitHub. When an item lands and its byte check passes, delete
     everything of that item outside git, on every machine: its staging, proof clones, scratch, inbox
     deliverables, evidence copies and agent worktrees. Keep the proof logs that its READY cites until the
     landing commit records the proof result, then delete those too."
  6. (owner 2026-12-23 11:05 PM; advisor 11:08 PM) "every script that copies, moves or deletes:
     `set -euo pipefail` in the first line; source and target typed as full paths; a stop if either is empty,
     is `/`, or is `/home/michael` itself; no `cd` before a copy; the list of what will be copied and its size
     is read first; the size is checked after."
- **Base sha (owner rules, 2026-12-19 9:47 PM).**
  1. Every brief names BASE_SHA; the agent's first command checks its worktree HEAD equals it and stops if not.
  2. Every launch report line states "base <sha>, main <sha>".
  3. Session-start checks include the repo HEAD on VM101, the Kamrui and SER8 against main; any mismatch is
     fixed or reported before the first launch.
  4. Every READY records its base sha; a READY whose base differs from the brief's is refused.
- **Every READY** has a `Base:` line with the full base sha, and a line naming its proof and scratch folder
  locations (or "none").
- Use every core (owner rule, 2026-11-29). Proofs, test runs and agent work run
  side by side whenever the work splits: a proof runs its suite list in parallel
  lanes, each lane in its own clone; an agent runs its suites side by side in
  separate folders. One suite at a time on one core breaks this rule.

**Keep agent context small (owner, 2026-12-07).**
- Send test output to a log file; read only the summary (`tail`, or `grep` for PASS/FAIL/ERROR), never the full output.
- Read files by line range (`grep -n`, `sed -n 'A,Bp'`), not whole; large files such as `meta_prediction_optimizer_anti_overfit.py` are never read in full.
- Read only the named section of a review or result file, not the whole file.
- One or two fixes per agent.
- Every launch carries `--max-turns` and `--cap`; the brief names exact `file:line` targets.

## Gemini reviews
Gemini (Google Antigravity CLI) is an occasional second reviewer on items Michael
chooses (owner ruling, 2026-11-26). Beta stays the standing reviewer.
- Only through `scripts/gemini_relay.py`; the rules are in
  `docs/exchange/GEMINI_RELAY_PROTOCOL.md`.
- Never run it without Michael's yes for that item. The request must quote his approval.
- Its reviews are not binding and hold nothing. Verify each finding yourself before
  reporting it.
- "Gemini may build (my 12-7 ruling)." (owner, 2026-12-19 10:11 AM, of his ruling of
  2026-12-07.) "every package gets a Claude attack, then Beta, then the owner's landing"
  (owner-approved block, 2026-12-21 5:48 PM). A session never edits, moves or deletes anything
  in `docs/exchange/from_gemini/`.
- It spends the weekly Gemini quota (about 480k tokens for the first relay review).
  Keep it occasional.
