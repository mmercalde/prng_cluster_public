# X-U34B-DESIGN R3 · Team Beta design review

## Prior record

**Finding 1 · ALREADY RECORDED · Governing launch references missing from the request's table.** Include the selfplay operating design for U-34's build order and D3, and the counted-run provisions of the delegated fleet plan and cache-policy review for Q6. The draft cites the operating design and cites the cache-policy review for timing. The latter also records the clean committed harness, deployed parity and verified freeze requirements. `docs/TFM_SELFPLAY_CURRENT_OPERATING_DESIGN_v1_0.md:318–322,332`, `docs/PROPOSAL_DELEGATED_FLEET_EXECUTION_v1_1.md:50–63,118–124`, `docs/exchange/from_beta/X-CACHE-POLICY_R2_BETA_REVIEW.md:93–96`, `v5.1:58–60,1022`.

I searched the master list, rulings, proposals, chapter audits, exchange and sync records for U-34, start status and late dispatch, socket ownership and close writes, admission and ACK deadlines, checkpoint durability, cache joins and launch provenance. I checked the owner rulings, the learning-loop section, the earlier Beta review, the attack and re-attack findings relevant to the six questions, and the governing references above. The rigs, host run logs, live ledgers, private remote, archived workspaces, Optuna internals and CuPy internals were outside the search. `CLAUDE.md:43–76`, `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:302–319,1160–1166`.

| Item | Label |
|---|---|
| D6.1 nonfatal flush, R2's boundary and reaping objections, Gate 12 startup checks | ALREADY RECORDED |
| Budget restart after a completed trial | CHANGES A RULING · Michael decided the change. His R3 answers fix the completion point and first-build policy. |
| v5.1's answers and the remaining admission and close races below | NEW |
| Recovery from study-ending causes | ALREADY RECORDED as an owner instruction. The master-list discrepancy is Finding 2. |

## Review record

- 2026-12-13 PST, VM101. Reviewed main and design base `73e0f5dd79285b5db66958229dd0ed33fd972e5a`. The source paths named in the request have an empty diff against `e8a4953`.
- All 18 draft SHA-256 digests and the three quoted exchange digests match. Below, `v5.1` means `docs/drafts/selfplay_u34_20261210/DESIGN_NOTE_U34B_v5_1.md`.
- `git status --porcelain` at first read

```text
?? docs/drafts/selfplay_u34_20261210/ATTACK_v4_s338a.md
?? docs/drafts/selfplay_u34_20261210/CHANGES_v3_to_v4.md
?? docs/drafts/selfplay_u34_20261210/CHANGES_v4_to_v5.md
?? docs/drafts/selfplay_u34_20261210/CHANGES_v5_to_v5_1.md
?? docs/drafts/selfplay_u34_20261210/DESIGN_NOTE_U34B_v4.md
?? docs/drafts/selfplay_u34_20261210/DESIGN_NOTE_U34B_v5.md
?? docs/drafts/selfplay_u34_20261210/DESIGN_NOTE_U34B_v5_1.md
?? docs/drafts/selfplay_u34_20261210/OWNER_QUESTIONS_v5.md
?? docs/drafts/selfplay_u34_20261210/OWNER_QUESTIONS_v5_1.md
?? docs/drafts/selfplay_u34_20261210/REATTACK_v5_s342a.md
?? docs/drafts/selfplay_u34_20261210/VERIFY_R2_LIVE_s333a.md
?? docs/exchange/to_beta/X-U34B-DESIGN_R3_ALPHA_REPLY_persistent_workers.md
```

## Positions

| Question | Position | Severity |
|---|---|---|
| Q1 · Provenance | NO OBJECTION | — |
| Q2 · Start resolution | SUGGESTION | — |
| Q3 · Boundary confirmation | OBJECTION | LIVE — A worker registering near the stage admission cutoff can lose its promised ACK window and abort an otherwise viable trial. |
| Q4 · Close transition | OBJECTION | LIVE — The reaper can stall on the initial `CLOSING` write before touching a socket, and an accepted socket awaiting registry insertion is outside the reaper's inventory. |
| Q5 · Between-trial proofs | NO OBJECTION | — |
| Q6 · Rig starter | SUGGESTION | — |

## Q1 · Provenance

The JSON round trip is the right comparison for the current record shape. The phase maps have integer keys in memory, and JSON decoding returns string keys. Hashing and parsing the same bytes binds the file used for ingress, while the normalized comparison binds its contents to the trial result. Keep the existing `validated is True` test on the parsed record. A13's nonempty phase map makes the raw-dict mutant meaningful. `miner/range_miner_coordinator.py:9132–9160,10797–10816,10821–10836`, `window_optimizer_integration_final.py:1374–1398`, `v5.1:897–918`.

`allow_nan=False` covers NaN and both infinities. The listed exceptions cover I/O and ordinary JSON encoding failures for this schema. Use the same strict encoding for Step 1's normalization, and make sure read-back, decoding and normalization failures keep the file, run and failing operation in the cause. A22's NaN injection covers `ValueError`. Put that arm in the A22 table as well as §3.6 and add a non-serializable-value arm for the separately named `TypeError` path. Both should preserve the ledger commit, produce `shutdown` and contribute zero candidates to ingress. `v5.1:477–491,505–511,897–913,1003`.

## Q2 · Start resolution

The distinction between a returned pre-launch failure and an unresolved call addresses B2. Require the returned status and a complete, per-start dispatch transcript before using the absence of `[dispatch]` as evidence. The current settle path forwards the child's exit status and writes its failure marker to stderr. A child returning 14 and a pre-launch cache failure can therefore share the same status. Keep both output streams, and test that exact collision alongside 11, 12 and 14 from pre-launch failures. An incomplete transcript or lost transport leaves the start `UNAVAILABLE`. A local failure qualifies only when the spawn itself failed before creating the worker. `scripts/launch_fleet_manual.sh:187–200,393–413`, `v5.1:569–595,1002`.

Exact flag/value pairs on a NUL-split argv and the script at `argv[1]` fit the two launch forms. Use the resolved script path or a path-component match, preserve the NUL boundaries through the remote helper, and recheck the observed process start time and identity before signalling on both hosts. Distinguish a failed or unreadable probe from an empty match set. The existing cache join is a precedent for exact tokens and transport/read status, and it probes a known PID. Add reused-PID and incomplete-probe cases alongside the argv decoy. `scripts/launch_fleet_manual.sh:345–350,393–403`, `scripts/gate12_cache_join_gate.py:48–61,90–99,191–216`, `v5.1:580–593,641–649`.

The dated addendum belongs beside the immutable close report. A one-time sweep at the next `open()` can still run before the delayed remote start. Keep that start unresolved across an empty sweep, and have a late success trigger targeted verification and reap when the start owner can still observe it. If another allocation needs that slot before the status settles, carry the unresolved disposition into its admission decision. Extend A12 to run the sweep *before* the delayed start and exercise the later resolution. `v5.1:569–601,690–700,992,1022`.

## Q3 · Boundary confirmation

Confirmation on the bound socket, checked at the actual stripe send, closes the R2 pre-claimed stripe bypass. The per-connection end-frame choice also covers a bound worker still awaiting its ACK when a trial commits. Preserve both checks even when the transport reconnects to the same worker ID. `miner/range_miner_coordinator.py:10087–10105,10706–10710,11547–11557,11714–11723,12061–12097`, `v5.1:414–436,496–507`.

The two admission clocks need an explicit join rule. The current 180-second timer is per unassigned stage and tests `len(_eligible())`. v5.1 adds confirmation to `_eligible()` and says the old window keeps counting registrations. With those changes alone, a required worker can register at 175 seconds and return a valid ACK at 181 seconds, inside its 15-second ACK window, yet the coordinator can already have aborted at the stage cutoff. Keep the stage cutoff for the required qualified registrations. Allow those registrations their own bounded confirmation window, and keep both cohort selection and dispatch gated on confirmation. Define which cause wins if the ACK expires or the connection drops. Test this collision at initial admission and retain A24's mid-trial reconnect arm. `miner/range_miner_coordinator.py:417,9722–9723,10257–10301`, `v5.1:318–323,438–453,1005`.

Fifteen seconds is a reasonable provisional CPU/`keep` setting. Hardware headroom, including `per_trial` directory creation under load, is **UNAVAILABLE**. Use monotonic deadlines and define the handling of a failed boundary send or an ACK dequeued after expiry. Record timeouts as well as successful ACK latencies in M7, and name M7 explicitly in the one-card build steps that set the timeout. `miner/range_miner_coordinator.py:10019–10029`, `miner/range_miner_worker.py:1616–1624`, `v5.1:438–453,1021–1023,1039`.

## Q4 · Close transition

**Reaper start and physical reap have different dependencies.** §4.1 correctly moves `CANCEL_SEEN` after reaper start. §4.2 then makes the reaper synchronously write `CLOSING` before touching the listener, sockets or workers. §4.6 calls for fsync at that state change. An I/O stall there prevents the reap from starting even though M6 can show a prompt thread start. Keep close-record I/O outside the allocation lock and off the path to listener shutdown and process reap. Extend A21(g) to block the `CLOSING` write itself, and assert socket closure and process disposition while it is blocked. A close report whose storage is still stalled remains `UNAVAILABLE`. `v5.1:531–541,603–634,731,1002,1036–1038`.

**The registry fence leaves one socket handoff unaccounted for.** Pause the serve loop immediately after `accept()` returns and before it enters the registry lock. The reaper can drain the queue, close the listener and find an empty registry while the serve loop still holds the accepted socket. Rejecting insertion once the serve loop resumes closes it eventually. It gives the reaper no handle while the loop is paused. Serialize allocation-mode nonblocking accept and registry insertion against close, or have a single listener owner hand off only sockets already in the registry. Keep `select`, reader startup, I/O and joins outside the critical section. Remove sockets from the close inventory only after shutdown or a tracked handoff. Add the pause **between** accept and registry insertion to A21(h2). `miner/range_miner_coordinator.py:9865–9904,10714–10725,11547–11557`, `v5.1:552–556,615–640,1002`.

The stated lock rule covers the wait on a returning start. I prefer exiting the accept/poll path on `CLOSING` and taking the coordinator's existing terminal path with the original cause. Sleeping `poll` is adequate as a fallback if exit needs one more terminal-state pass. `miner/range_miner_coordinator.py:9725–9727,9773–9776,9865–9876,10673–10725`, `v5.1:547–556,627–633`.

## Q5 · Between-trial proofs

The three current removal sites are EOF, read deadline and duplicate refusal. The proposed pair refusal adds the fourth. A universal transfer rule plus `is_alive()` on both sets of retained thread handles at admission closes the stale-snapshot gap. A26 should exercise both outcomes for an evicted handle, still alive at the check and exited after teardown but before the check. `miner/range_miner_coordinator.py:9903–9904,10087–10096,10218–10227,10714–10725,11658–11668`, `v5.1:325–328,821–840,996`.

Zero pending records plus no rise in the failure counter across the forced flush is the D6.1 proof requested in R2. A legitimate empty tail needs no new write. The write-and-validate transaction updates the installed sequence and flush count only after success. Keep A15's nonempty failed-write and empty-tail cases, and the owner's decision to stop the allocation study with a named cause while preserving the completed trial. Where the Step 1 record checks the installed checkpoint files, retain their file SHA-256 values under the hash policy as well as the logical `canonical_state_digest`. `window_optimizer_integration_final.py:779–803,837–866,870–909,1397–1409`, `window_optimizer_bayesian.py:117–151`, `docs/TEAM_ALPHA_D6_1_RETURN_TO_BETA.md:73–79`, `CLAUDE.md:158`, `v5.1:798–819,1088`.

## Q6 · Rig starter

Step 8 covers the startup identity join, environment reread, refusal on failed freeze and independent wait evidence. Make three existing checks explicit in the carry-forward. Verify the full set of configured slots independently of the successful dispatch rows. Record the invoked entry point, starter and gate hashes with checked Git identity before the first dispatch, so the evidence frozen later describes what actually ran. Release parked workers only after those checks succeed and the listener for this allocation is ready. Gate 12 records launch provenance before dispatch, verifies the join and freeze before release, and puts a bind check in front of the release operation. The new backend already owns the listener and can check that object directly. `scripts/launch_fleet_manual.sh:510–533`, `gate12_launch.sh:271–318,406–437,487–503`, `v5.1:189–196,1020–1024`.

Keep the raw per-start return code, terminal source, ACK or refusal and both output streams before aggregating launcher success. The present shell waits on each dispatch and only then computes its aggregate result. Preserve a child's raw exit in the rig-side wait record even if the starter uses a distinct dispatch status for post-launch failure. Test a zero status without a positive ACK and a missing configured slot, in addition to Q2's status collision and late return. `scripts/launch_fleet_manual.sh:393–414,442–467,510–533`, `v5.1:569–593,716–721,1022`.

## Other findings

**Finding 2 · NEW · The named B148 row is absent from the reviewed master list.** The owner log confirms the instruction, and both the request and v5.1 name B148. At this read the tracked list has no B148 match and the working copy has no diff for that file. Carry the actual B148 row with the exchange as stated, so recovery from the study-ending causes has a durable master-list entry. `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:1160–1166`, `docs/exchange/to_beta/X-U34B-DESIGN_R3_ALPHA_REPLY_persistent_workers.md:99`, `docs/TODO_CONSOLIDATED.md:369–373`, `v5.1:1088`.

## Checks and limits

Ran Git and hash checks, targeted source and prior-record searches, and two local synthetic checks after activating `~/venvs/torch`. Python confirmed raw dictionary inequality, JSON-normalized equality, and the `ValueError` and `TypeError` cases. A shell stub confirmed that a post-start status 14 can carry its only dispatch marker on stderr. The kernel socket probe was **UNAVAILABLE** because the sandbox refused socket creation. The admission and close findings follow from the cited control flow and the draft ordering. The proposed gates, GPU cache decisions, rig behavior, speed and unseen-draw hit rate are **UNAVAILABLE**. Michael's recorded go governs the CPU build. This is Beta's design position for the build and the pre-commit review. `logs/e2e_session/OWNER_RULING_four_track_lanes_20261209.txt:1160–1166`, `v5.1:1014–1018`.
