# Changes, design note U-34 (b): v5.1 to v6 (s350a, 2026-12-13)

## Prior record

- **Searches run:** none new. s349a's searches (`VERIFY_R3_LIVE_s349a.md`, Prior record 1: `X-U34B`, `boundary_ack_timeout`,
  `admission_timeout\|WORKER_ADMISSION_TIMEOUT`, `begin_close\|reaper`, `CLOSING`, `B148`, `s349a`, with `/bin/grep -rl` over
  `docs/PROJECT_FILE_CATALOG.md docs/TB_RULING_* docs/TB_RULING_REQUEST_* docs/PROPOSAL_* docs/CHAPTER_* docs/*_AUDIT.md
  docs/TODO_CONSOLIDATED.md docs/BACKLOG.md docs/LEADS.md docs/exchange/` at `73e0f5d`) cover every subject v6 touches. s350a read the three
  Finding 1 references at `73e0f5d` at the lines given below.
- **Documents that decide or record the subject:** Beta R3 review (`docs/exchange/from_beta/X-U34B-DESIGN_R3_BETA_REVIEW.md`, sha256
  `51135fbb...dfd2`); s349a (`VERIFY_R3_LIVE_s349a.md`, sha256 `f57bac41...a6ca4`); v5.1 (sha256 `5e1bbffb...206b`) and its owner answers of
  2026-12-13 18:13 (v5.1 section 10, not reopened); owner ruling 2026-12-13 18:31 (quoted from brief s350a).
- **Labels:** Q3, Q4a, Q4b are ALREADY RECORDED as defects (R3; s349a HOLDS); their design answers are NEW. The suggestions and Finding 1 are
  ALREADY RECORDED (R3; s349a `:157-190`); their answers are NEW. Nothing CHANGES A RULING.
- **Not searched:** the host and rigs, ser8 archives, the private repository, project files outside the repository, `logs/e2e_session/`
  (git-ignored; the 18:31 ruling is quoted from the brief).

## Rows

"v6" line numbers are of `DESIGN_NOTE_U34B_v6.md` in this folder. "R3" = the Beta R3 review line; "s349a" = `VERIFY_R3_LIVE_s349a.md` line.

| Item | R3 line | s349a line | v6 section (line) | What changed |
|---|---|---|---|---|
| X0 this round | — | — | Prior record 0b (:5-25), label row (:127), About this version (:141) | v6 header, inputs with sha256, owner 18:31 quoted, labels, re-read anchors |
| **Q3 LIVE** join rule | :66 | :65-96 (P1 :85-93) | 3.5 "How the stage admission cutoff and the ack window join" (:492-538); 3.3 (:352) | Stage cutoff counts **qualified** registrations; each gets its own bounded ack window (latest end cutoff + `boundary_ack_timeout`); cohort and dispatch gated on confirmation; cause order: refused ack, expired window (`boundary_unconfirmed` even after cutoff), drop/failed send (not terminal before cutoff; `worker_admission_timeout` naming the drop after it), cutoff short |
| Q3 monotonic deadlines | :68 | :72-73 | 3.5 join rule, "Monotonic deadlines" bullet | Allocation-mode stage clock and ack windows on `time.perf_counter()`, the clock of `FRAME_ARRIVAL_ATTR` (COORD:477, 6059-6060); wall time kept for records |
| Q3 failed `trial_boundary` send; ack dequeued after expiry | :68 | :173-174 | 3.5 join rule, two bullets | Failed send = transport loss (cause row 3, `trial_boundary_send_failed`); lateness decided by the frame's arrival stamp, expiry declared only on a pass whose drain ended `empty` (COORD:10026-10027) |
| Q3 M7 records timeouts; named in one-card steps | :68 | :173-174 | 3.5 join rule "M7 records"; 4.6 (:903); 8.2 steps 7 (:1202) and 9a (:1204); 8.3 M7 (:1220) | Every window outcome recorded (`accepted`, `refused`, `expired`, `late`, `dropped`, `send_failed`); M7 named in the steps that set `boundary_ack_timeout` |
| Q3 confirmation and end frame across reconnect to same id | :64 | :172 | 3.5 "[v6 Q3] Kept across a reconnect" (:458-462) | Stated explicitly: nothing keyed on worker id carries confirmation or the end-frame choice |
| Q3 A24 175 s / 181 s arm | :66 | :82-83, P1 :88 | 8.1 A24 (:1186) | Admission-collision arms (175/181 admitted; 175 no ack; 181; drops at 178 and 183; failed send; arrival vs dequeue; clock jump; reconnect) and mutants |
| Q3 bounds and declared changes | :66 | — | 4.3 (:841); Q12 (:1057); 9 UNVERIFIED (:1247) | Bound row; admission test and stage clock in `serve_trial`'s declared list; arrival-stamp coverage UNVERIFIED |
| **Q4a LIVE** close-record I/O | :72 | :98-122 (P2 :110-122) | 4.2 lock rule and "The record writer" (:645-658); step 1 (:751); step 6 (:814); 4.1 (:620) | No file I/O under the allocation lock; one record-writer thread; `CLOSING` and `CANCEL_SEEN` writes queued, never on the reaper's path to listener/socket close, SIGTERM or process checks; a close report not on disk by the deadline is `UNAVAILABLE` |
| Q4a A21(g) | :72 | :104, :106-108 | 8.1 A21 (:1183) | Blocks the `CLOSING` write itself; asserts listener and registry sockets closed, SIGTERM sent and dispositions recorded while blocked; mutants: synchronous write, write under lock |
| Q4a bounds, records, M6 | :72 | :104 | 4.3 (:839-840); 4.6 (:900); 8.3 M6 (:1219); 9 (:1245) | Reaper start to listener/socket close and SIGTERM measured, including with the store blocked |
| **Q4b LIVE** accept fence | :74 | :124-155 (P3 :141-155) | 4.2 step 2 (a) "The accept fence" (:759-775), (b) note (:782) | Non-blocking listener; `select` outside any lock; under the lock: state `OPEN`, one non-blocking `accept()`, registry insert; no accept on `CLOSING`; wrap, reader start, I/O, joins outside; removal from inventory only after shutdown/close or a recorded handoff; fence acquired with time left or `UNAVAILABLE` |
| Q4b A21(h2) pause between accept and insert | :74 | :133, :155 | 8.1 A21 (:1183) | Pause hook inside the fence; reaper lists and closes the socket before the close report; mutants: insert after fence release, accept on `CLOSING` |
| Q4b Beta's preference: exit on `CLOSING` | :76 | :175-176 | 4.2 step 2 (c) "[v6 Q4b] Beta's preference taken" (:792-797) | Serve loop leaves accept/poll on `CLOSING` and takes `fail_trial` with the original cause; R4's sleeping `poll` kept as fallback only |
| Q4b UNVERIFIED | — | — | 9 (:1243) | Accepted socket's blocking mode after a non-blocking listener; set explicitly and asserted |
| Q1 strict encoding in Step 1; causes keep file, run, operation; keep `validated is True` | :50, :52 | :159-162 | Q13 "[v6 Q1]" (:1077-1082) | `json.dumps(..., sort_keys=True, allow_nan=False)` in check (4); every refusal names path, run id and operation; `.get("validated") is True` (STEP1:1384) kept |
| Q1 NaN arm in A22's table; TypeError arm | :52 | :159-161 | 3.6 step 3 (:576); 8.1 A22 (:1184) | NaN (`ValueError`) and non-serializable (`TypeError`) arms in the table: `provenance_write_failed`, ledger commit kept, `shutdown`, zero ingress candidates; mutants |
| Q2 (a) status plus complete two-stream transcript | :56 | :163-165 | 4.2 "[v6 Q2a]" (:682-693); 4.6 (:907); A21 (f) | `NEVER_STARTED` needs 11/12/14, complete transcript, no `[dispatch]` in either stream, and for 14 the `[cache] REFUSE` line; incomplete or ssh 255 = `UNAVAILABLE`; local only if spawn raised; collision test |
| Q2 (b) argv match, NUL boundaries, recheck before signal, failed probe ≠ empty | :58 | :166-168 | 4.2 "[v6 Q2b]" (:709-720); A21 (f) | Resolved-path or two-component match of argv[1]; base64 per-section probe as `gate12_cache_join_gate.py:48-61, 90-99, 191-216`; start time and cmdline re-read before signal on both hosts; reused-pid and incomplete-probe tests |
| Q2 (c) addendum, empty sweep, late success, slot disposition, A12 | :60 | :169-171 | 4.2 "[v6 Q2c]" (:729-738); 4.6 (:908); 8.1 A12 (:1173) | Empty sweep keeps a start unresolved; late success triggers targeted verify and reap; a slot with an unresolved start is refused at the next admission (clearing without a person: B148, later); A12 sweeps before the delayed start |
| Q5 A26 both outcomes for an evicted handle | :80 | :177-178 | 8.1 A26 (:1177) | Alive at the check: fails; exited after teardown, before the check: passes |
| Q5 checkpoint file sha256 beside `canonical_state_digest`; keep A15 and the owner's stop | :82 | :179-180 | Q9 item 2 (:982); 4.6 (:902) | File sha256 of each installed member (`_ctx.member_paths()`, STEP1:806) recorded; unreadable member = `ok = false`; A15 cases and owner answer 1 kept |
| Q6 (a) configured slots, launch provenance, release order | :86 | :181-183 | 8.2 step 8 "[v6 Q6a]" (d)-(f) (:1203) | Slots from committed fleet definition (`launch_fleet_manual.sh:510-514`, `gate12_launch.sh:271-275`); entry point, starter, gate hashes and checked Git identity before first dispatch (`gate12_launch.sh:276-312`); release only after checks and the allocation's own listener object is ready (`gate12_launch.sh:487-493`) |
| Q6 (b) raw per-start record before aggregation; tests | :88 | :184-185 | 8.2 step 8 "[v6 Q6b]" (:1203); 4.6 (:907) | Raw rc, terminal source, ACK/refusal, both streams kept before aggregation (`launch_fleet_manual.sh:442-467`); child's raw exit kept in the wait record; tests: zero status without ACK (`:458-461`), missing configured slot |
| Finding 1 three references | :5 | :186-188 | Prior record 2 table (:101-103) | `TFM_SELFPLAY_CURRENT_OPERATING_DESIGN_v1_0.md:318-322, :332`; `PROPOSAL_DELEGATED_FLEET_EXECUTION_v1_1.md:50-63, :118-124`; `X-CACHE-POLICY_R2_BETA_REVIEW.md:93-96`, each read at `73e0f5d` |
| O1 owner 18:31 | — | — | Section 10 (:1277-1278) | One line: no R4; Beta reads v6 with the code at the before-commit review; CPU build on his go |
| Finding 2 (B148 row) | :92 | :189-190 | not in v6 | Out of this brief's scope; carried with the exchange (`B148_ROW_s348a.md`, this folder) |

Not done here, by the owner's order: the attack by an agent that did not write v6 (next); no R4 to Beta.

## SHA256SUMS

```
5e1bbffbae223c9ea147cda64194c85311a2af80e503ea901f36302b5fb5206b  DESIGN_NOTE_U34B_v5_1.md
f57bac414f447e88352060def013b97895396554d86077042d65e38bd34a6ca4  VERIFY_R3_LIVE_s349a.md
51135fbb49e7dceb9aa35f83d011780dcf4d65157b63a8b78052cbb8c567dfd2  ../../exchange/from_beta/X-U34B-DESIGN_R3_BETA_REVIEW.md
8de8b74f459236b57e8ce035949749a673bfde3aea4c606997399600e1290115  ../../exchange/to_beta/X-U34B-DESIGN_R3_ALPHA_REPLY_persistent_workers.md
289aeed13ab68106773c7af136f9356fcbb375a76afd3987ce6ed7de16d95042  DESIGN_NOTE_U34B_v6.md
```
