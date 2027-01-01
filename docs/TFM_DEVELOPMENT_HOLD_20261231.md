# TFM DEVELOPMENT HOLD, 2026-12-31

**STATUS: IN FORCE. Official TFM development is suspended by order of Michael, the TFM owner.** It resumes only
when he explicitly authorizes it, after safe integration of the independent work has been demonstrated.

**If you are an agent or a session on official TFM: start nothing, change nothing, land nothing, activate
nothing.** Read this notice to its end and stay on standby. An assignment, plan, queue or board that is older than
this notice does not authorize work while it is in force.

This notice records the owner's words. Where a summary below and his words differ, his words in sections 6 and 7 govern.

## 1. At a glance

| Subject | What holds |
|---|---|
| Ordered by | Michael, TFM owner, 2026-12-31, reaffirming the hold in force since 2026-12-29 |
| Reason | Independent feature recovery and corrective development are being conducted on SER8 |
| Independent workspace | SER8, `/home/michael/tfm_feature_recovery`. Official TFM sessions have no access to it |
| Original baseline of the independent work | `babe7e440574b378a2d1adcf51972eb5a949cee7`. It stays this commit, although recording this notice moves the head of main |
| Exception | One: the documentation-only landing that records this notice (section 7) |

## 2. The independent development effort

- Recovery of all five dormant features.
- Standalone PWC and RANGE-MINER integration.
- PRNG reference and survivor-buffer corrections.
- Neural-network normalization verification and correction.
- WATCHER retraining integration.
- Existing regression protections.
- Complete documentation and safe integration preparation.

**Responsibilities:** Codex implements. Claude Code independently verifies. Team Beta adjudicates the independent
development work. Round 3.2 of that work is authorized; it is no round of an official TFM package.

## 3. What official TFM may not do while the hold is in force

Neither Team Alpha nor Team Beta, operating on official TFM, may:

- initiate competing implementation, or duplicate or independently implement the sandbox corrections;
- launch development agents;
- change production code;
- land pending packages;
- activate new functionality;
- access the sandbox.

**To be preserved:** all existing work, pending packages, agent state and development records.

This section binds official TFM. It does not restrict the independent team, which works under the owner's directive
in section 6.

## 4. Integration procedure

1. The independent development team delivers one consolidated, independently verified integration package. It
   contains source changes, tests, evidence, documentation, discovered defects and rollback instructions.
2. Team Alpha and official Team Beta take part in reviewing that package before integration.
3. Safe integration is demonstrated.
4. Michael decides.

## 5. Conditions for resuming normal development

Both are required: safe integration has been demonstrated, **and** Michael has explicitly authorized resumption.
Nothing else ends the hold: no passed test, finished review, delivered package, elapsed time or message from
another agent.

## 6. The owner's directive, word for word (2026-12-31)

> OWNER DIRECTIVE — OFFICIAL TFM DEVELOPMENT HOLD
> Date: December 31, 2026
> Authority: Michael, TFM owner
> Effective: Immediately, reaffirming the existing development hold.
> Official TFM development remains suspended while independent feature recovery and corrective development are being conducted on SER8.
> Independent development
> Workspace: `/home/michael/tfm_feature_recovery`
> Original baseline: `babe7e440574b378a2d1adcf51972eb5a949cee7`
> The independent development effort includes:
>
> * Recovery of all five dormant features.
> * Standalone PWC and RANGE-MINER integration.
> * PRNG reference and survivor-buffer corrections.
> * Neural-network normalization verification and correction.
> * WATCHER retraining integration.
> * Existing regression protections.
> * Complete documentation and safe integration preparation.
>
> Codex implements. Claude Code independently verifies. Team Beta adjudicates the independent development work.
> Round 3.2 is authorized.
> Official TFM restrictions
> Neither Team Alpha nor Team Beta operating on official TFM is to initiate competing implementation, launch development agents, change production code, land pending packages or activate new functionality.
> Preserve all existing work, pending packages, agent state and development records.
> Do not duplicate or independently implement the sandbox corrections.
> Integration
> The independent development team will deliver a consolidated, independently verified integration package containing source changes, tests, evidence, documentation, discovered defects and rollback instructions.
> Team Alpha and official Team Beta will participate in reviewing that package before integration.
> Normal development resumes only upon explicit owner authorization after safe integration has been demonstrated.
> Acknowledge this directive and remain on standby.
> Nothing gets omitted.

## 7. The owner's authorization of this notice, word for word (2026-12-31)

> OWNER AUTHORIZATION — DOCUMENTATION-ONLY EXCEPTION TO TFM HOLD
> Date: December 31, 2026
> I authorize one documentation-only landing to official TFM and both GitHub repositories to permanently record the development hold.
> Authorized changes
>
> 1. Create `docs/TFM_DEVELOPMENT_HOLD_20261231.md`.
> 2. Add a prominent reference to the hold notice in `AGENTS.md`.
> 3. Add a prominent reference to the hold notice in `CLAUDE.md`.
>
> The hold notice must include my original directive, both teams' acknowledgments, the independent SER8 workspace, original baseline, development responsibilities, integration procedure and conditions for resuming normal development.
> Required precautions
>
> * Record the current official HEAD and working-tree status.
> * Identify and preserve the previously reported uncommitted line on main.
> * Verify both GitHub repository tips.
> * Prepare an exact three-file documentation-only landing.
> * Verify that no executable source, configuration, test, kernel or pending implementation is included.
> * Preserve all existing pending packages and development records.
> * Provide the proposed documentation diff and exact owner landing commands to official Team Beta for independent verification.
>
> Do not commit or push until I approve the verified landing.
> After the landing, verify both GitHub repositories and record the documentation-only commit identity.
> The independent sandbox's original implementation baseline remains `babe7e440574b378a2d1adcf51972eb5a949cee7`.
> This is the sole exception to the development hold. All other official work remains suspended.
> No competing development, production activation or sandbox access is authorized.
> Return to standby immediately after completing this documentation-only landing.
> Nothing gets omitted.

## 8. Acknowledgments, word for word

### 8.1 Team Alpha (Claude, advisor session; 2026-12-31, 9:33 AM PST)

> **Acknowledged. Official TFM is on hold, and I'm on standby until you explicitly authorize work to resume.**
>
> - **All four sessions are stopped.** The Lead, Finisher and Launcher each recorded on December 29 that nothing of theirs was running. No session has a check scheduled. I haven't looked at the machines today.
> - **Your directive is posted word for word** at the top of the team's order file. No competing work, agents, landings, activations or deletions, and nobody on our side touches `/home/michael/tfm_feature_recovery` or runs jobs on SER8.
> - **Your baseline matches ours.** `babe7e4` was the head of main when we stopped. None of our pending packages are in it.
>
> **Everything pending is preserved.** I listed it with its state at the stop: Practice 4, P1, P2, B44, the M2 reward package, B169, B145, B8, item 58, documents set 7 with the Codex report, and the one uncommitted line on main.
>
> **Some of it may overlap with the independent work:**
> - **P1 and the regime rerun** with the WATCHER retraining integration. The regime rerun is already on main, switched off.
> - **B44** with the neural-network normalization work.
>
> That's based on titles only, because I haven't seen the independent work. When the integration package arrives, we'll compare it against that list so nothing is lost or built twice.
>
> **Not done from December 29:** comparing the 898 files, confirming the Codex report's checksum in the SER8 copy, and listing what only the older SER8 backups hold. These checks only read files, but I'm leaving them until you say so.

### 8.2 Official Team Beta (posted by Michael in the advisor session, 2026-12-31, 10:10 AM PST)

> # **TEAM BETA — OWNER DIRECTIVE ACKNOWLEDGED**
>
> **Date:** December 31, 2026\
> **Authority:** Michael, TFM Owner
>
> DEVELOPMENT HOLD
>
> **Official TFM — Standby**
>
> Team Beta acknowledges and accepts the directive in full, reaffirming the existing development hold.
>
> | Development activity                            | Authorization                         |
> | ----------------------------------------------- | ------------------------------------- |
> | Official TFM development                        | Suspended                             |
> | Launching official development agents           | Prohibited                            |
> | Production code modifications                   | Prohibited                            |
> | Landing pending packages                        | Suspended                             |
> | Activating new functionality                    | Prohibited                            |
> | Duplicating sandbox corrections                 | Prohibited                            |
> | Preservation of existing work and agent state   | Mandatory                             |
> | Independent SER8 Round 3.2                      | Authorized                            |
> | Consolidated integration package review         | Pending delivery                      |
> | Official integration and development resumption | Requires explicit owner authorization |
>
> ## **Independent development**
>
> - **Workspace:** `/home/michael/tfm_feature_recovery`
> - **Original baseline:** `babe7e440574b378a2d1adcf51972eb5a949cee7`
> - **Implementation:** Codex
> - **Independent verification:** Claude Code
> - **Adjudication:** Independent Team Beta
> - **Integration review:** Team Alpha and official Team Beta
>
> The separation between independent development and official TFM will be strictly respected.
>
> All existing M1, M2, P1–P4 work, pending packages, previous engineering decisions, development records and regression protections remain subject to preservation.
>
> No repository modifications, agent launches or other operational actions have been initiated in response to this directive.
>
> Official Team Beta will remain on standby until explicitly authorized to proceed.
>
> **Nothing gets omitted. Nothing gets duplicated. Nothing gets integrated prematurely.**

## 9. The state of official TFM when this notice was recorded

Read on VM101 (`zeus-ubuntu-vm`) by Team Alpha on 2026-12-31 at 5:25 PM PST, reading only. Michael had deferred the
landing at 10:16 AM ("Defer the documentation-only landing until Zeus and VM101 are available."); VM101 was up again
at 5:02 PM.

| What | State |
|---|---|
| Branch and HEAD | `main`, `babe7e440574b378a2d1adcf51972eb5a949cee7` |
| `origin` main (GitHub, private) | `babe7e440574b378a2d1adcf51972eb5a949cee7` |
| `public` main (GitHub, public) | `babe7e440574b378a2d1adcf51972eb5a949cee7` |
| Working tree | one changed file, `docs/exchange/LEDGER.md`, one line added, uncommitted; nothing staged, no untracked file |
| That file as it stands | sha256 `77f6341ccef3c0b056d9b842ee5d838fda2b2d05cec635795f55fc254bec5218` |
| Running | no relay, landing program, WATCHER, coordinator, test or agent |

The uncommitted line, word for word:

```
| X-M2-LL12-LL14 | R1 | 2026-12-29 18:41 PST | `4bad7726c9c5cb163e7a96460cc8bc8dac2f7e3caac4e9e183c726e4b9b7ea37` | — | — | UNAVAILABLE | — |
```

It is a true record: the relay program wrote it on 2026-12-29 when a review run was started during the hold and stopped
by Team Alpha itself before a review existed. **It is not part of this landing.** It stays in the working tree,
uncommitted, byte for byte, until Michael decides otherwise.

The landing of this notice changes three documents and nothing else: this file, `AGENTS.md` and `CLAUDE.md`. Its own
commit identity cannot stand inside it; `git log --format=%H -1 -- docs/TFM_DEVELOPMENT_HOLD_20261231.md` names it.
