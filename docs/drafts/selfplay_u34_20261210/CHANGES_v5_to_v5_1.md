# Changes, design note U-34 option (b), v5 to v5.1 (s344a, 2026-12-13)

## Prior record

As `DESIGN_NOTE_U34B_v5_1.md`, Prior record 0a (s344a's record and searches at `73e0f5d`) and 0 (s341a's). Input:
`REATTACK_v5_s342a.md` (sha256 below), written by an agent that wrote neither v4 nor v5, per the owner's order of 2026-12-13 16:33.
Every row below is NEW (raised by s342a on v5; its own label); none changes a ruling. Option (b), decisions 1-4 of 2026-12-11 07:28 and D3
are unchanged. Not searched: the rigs and hosts, ser8 archives, the private repository, project files outside the repository.

## Record

- Worktree `20261213-175519-s344a`, main `73e0f5d`. Copied unchanged: from s341a `DESIGN_NOTE_U34B_v5.md`, `CHANGES_v4_to_v5.md`,
  `OWNER_QUESTIONS_v5.md`, `VERIFY_R2_LIVE_s333a.md`; from s338a `ATTACK_v4_s338a.md`; from s342a `REATTACK_v5_s342a.md`; from s336a
  `DESIGN_NOTE_U34B_v4.md`, `CHANGES_v3_to_v4.md`. Each copy matched its source (`cmp`), and every file that `CHANGES_v4_to_v5.md`'s
  SHA256SUMS block lists matches it, including that file's own above-the-heading hash `2b9014b9...cd5805a`.
- v5.1 = v5 with one sentence per R item, each marked **[v5.1 Rn]**, plus three bookkeeping edits: the title says v5.1; Prior record 0a
  is new; section 10 points to `OWNER_QUESTIONS_v5_1.md` and holds the placeholder `[OWNER ANSWERS: pending]`. A word-level diff against v5
  removes only the token `(v5)` in the title. Design only: no code, no test, no probe, nothing launched, no tracked file edited, no commit.
- Every anchor the new sentences cite was re-read at `73e0f5d` by s344a (listed in v5.1 Prior record 0a).

## One row per re-attack item

| Item | Re-attack (s342a) "Needs" | Where in v5.1 | What v5.1 says | Followed as asked? |
|---|---|---|---|---|
| **R1** NIT | Name `OSError`, `ValueError`, `TypeError` as `provenance_write_failed`; A22 arm injecting a NaN threshold | 3.6 step 3, after "[v5 B1]" | The per-run writer turns all three into `provenance_write_failed`, exception named (today's writer catches only `OSError`, COORD:10834); A22 arm with a NaN threshold asserts that cause, `shutdown` and the kept ledger commit | Yes |
| **R2** NIT | Script token at argv[1]; scan excludes own pid and ancestors; decoy arm in A21 (f) | 4.2 "How the token search matches", after the Gate 12 citation | argv[1] must end in `miner/range_miner_worker.py` (both launch lines put it there, `launch_fleet_manual.sh:347, 399`; the local starter does the same); own pid and ancestors excluded; A21 (f) decoy arm that must survive the reap | Yes |
| **R3** NIT | Say what follows an `UNAVAILABLE` start after the report | 4.2, after "One resolution per start" | A late-returning start call writes into a dated addendum beside the closed record, never into the close report; the next `open()`'s orphan sweep (A12, new arm) re-searches every `UNAVAILABLE` start of an earlier closed record, reaps, and records it there with its sha256 in the new allocation's record; a late worker cannot join another allocation (3.3) | Yes. v5.1 chose the addendum so the close report stays immutable once written |
| **R4** NIT | Accept the serve-loop spin after the listener close, or check `CLOSING` | 4.2 step 2 (c) | In allocation mode the `except (OSError, ValueError)` branch (COORD:9870) sleeps `poll` when the state is `CLOSING`, keeping today's pass rate (COORD:9655); no allocation: unchanged | Yes, the `CLOSING` check (not the spin): the coordinator runs inside Step 1's process on VM101, and a spinning loop there for up to M1 is avoidable at one branch |
| **R5** NIT | `open()` checks staging through `resolve_coordinator_staging_dir` | 3.6 step 3, after "[v5 G7]" | `open()` calls the resolver (COORD:12181-12206) with the same two inputs as `run_trial_miner` (COORD:12589), never Step 1's raw `coordinator.staging_dir` (STEP1:2209); the alias case opens; only the resolver's refusal is `OPEN_FAILED: no staging_dir` | Yes |
| **R6** NIT | The 15 s ack start value is unargued for `per_trial`; M7 covers it | 3.5, after "[v5 G2] The ack deadline runs per connection" | "No GPU work" holds for `keep`; under `per_trial` (rigs) the ack follows a kernel-table empty and a `mkdir` on a possibly loaded CT (L-7), so each card's value comes from M7's repeats for its card type and kernel action, not the 15 s start; until then a short value fails closed as `boundary_unconfirmed` | Yes |
| **R7** GAP | Split owner question 2 row 6; flag-selectable alternatives off by default; a reason for each | `OWNER_QUESTIONS_v5_1.md` question 2 (2a-2d); v5.1 section 10 pointer | Rows 6a died / 6b quarantined at registration / 6c unconfirmed at trial end / 6d stripe refusal; v5's default kept for each; 6b and 6c each get the alternative as a flag, off by default, with the lead's recommendation and reason | Yes. Design default unchanged |

## Not done in v5.1

- No owner decision changed or taken. The batch waits for Michael (`OWNER_QUESTIONS_v5_1.md`).
- No probe run. R1's exception class is s342a's probe (its Appendix); the other rows are by reading at `73e0f5d`.
- Nothing about speed or hit rate.

## SHA256SUMS

The CHANGES line is the sha256 of this file **above** the `## SHA256SUMS` heading (a file cannot carry its own full hash). Check with
`sed '/^## SHA256SUMS/,$d' CHANGES_v5_to_v5_1.md | sha256sum`.

```text
5e1bbffbae223c9ea147cda64194c85311a2af80e503ea901f36302b5fb5206b  DESIGN_NOTE_U34B_v5_1.md
5132e43abae67e85fdf7b499c76cdc3808ff8eb4b464abd11f954517b0d04305  OWNER_QUESTIONS_v5_1.md
82b8179040cc749e7a82d987829fb23978b475ebf6b53aa1decbac33aa613aa9  DESIGN_NOTE_U34B_v5.md
03f4afe94a13617f827256e94848faa9edd6816c48e563609462ed802fe44c80  OWNER_QUESTIONS_v5.md
aca5957cecc64abc23758ab461ed530b100f8ff8a50e4ad17224f3bc7df151fe  CHANGES_v4_to_v5.md
06670548278f2575900b981b290499c889495665b98e76521931b00ebafc0792  REATTACK_v5_s342a.md
e8c7629e0446a0c7ae977477d9e361ec28a25baf03dfea4cff7145b07b1ae28c  CHANGES_v5_to_v5_1.md (content above the SHA256SUMS heading)
```

(Lead 2026-12-13 18:20: DESIGN_NOTE_U34B_v5_1.md hash above updated after the owner answers were written into section 10.)
