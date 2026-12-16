# d2 (B136) full proof — report (lead, 2026-12-15)

Proof folder: VM101 `~/tfm_worktrees/d2proof-20261214/` (BASE = 624ebf8; NEW = 624ebf8 + `logs/package_d2.diff`, 15 paths,
hashes `logs/SHA256SUMS_intree.txt`). Events: `logs/events.txt`. Lead notes: `logs/PROOF_NOTES_lead.md`.
Owner proof rules: one proof at a time; a red identical in BASE and NEW is pre-existing and not rerun; each suite runs the same
way in both copies.

## 1. Suite lanes (2026-12-14, 13:10 to 21:02)
- 341 rows per lane (233 pytest + 108 script). BASE: 176 rc 0, 45 rc 1, 11 rc 2, 1 rc 3, 108 rc 5. NEW: 174 rc 0, 47 rc 1,
  11 rc 2, 1 rc 3, 108 rc 5. Comparison: `logs/compare_lead_final.txt`.
- Same red in both copies: 22 pytest and 33 script suites, plus pwc_stage2b rc 3 in both (pre-existing; not rerun).
  `test_s172_admission_stall` is a main red (G-SCOPE "added ['validate_skip_delivery'] removed []" in both copies).
- Six differences, all accounted for: flag W3 (NEW only; stale test fixture, fixed by s377a, test file only), b109 (BASE only,
  fixed by d2), item4b (BASE only, 15:57 clean-up), phase4 Gate 22 (NEW only, uncommitted package), brief_i_mutants B43 (NEW only,
  uncommitted package), stale_chunk `/dev/shm/prng` (NEW only, both lanes at once).
- **Note (owner 2026-12-15 12:37):** the lanes ran with the 2026-12-14 test-output folders left in `data/` in both copies
  (see section 3); `git clean` never removed them. The suite lanes stand; no lane rerun.

## 2. Reruns (2026-12-15, quiet VM101, one suite at a time, both copies; owner 2026-12-14 20:51)
- item4b: rc 0 both; 34/34 gates, 32/32 mutants.
- test_flag_model_binding with s377a's fixed file: 60 passed both.
- test_s172_phase4_coordinator and test_s172_window_anchor_brief_i_mutants: rc 0 both; NEW with the package as a local commit
  14a7667 after its push route was disabled and a push was refused; commit dropped afterwards, NEW back at 624ebf8 + package, hashes OK.
- test_step3_stale_chunk_repro, alone: 15/15 both.
- One lead error: a read-only `git status` in NEW held `index.lock` during the script's reset, so NEW's stale_chunk reset stopped by
  design; only that step was rerun (15/15). Rule since: no git in BASE/NEW while a proof script runs there.

## 3. land_defaults (tests/test_ch14_diag_land_defaults.py)
| Run | Guard | Result |
|---|---|---|
| single, 08:28-09:43 | 4500 s | cut by its guard under load (relays, clones, reset; load ~14): 96 PASS / 0 FAIL each, identical; the last 7 non-mutant checks (BOUNDARY, LAND, NC) never printed. Not accepted. |
| compare, 09:43-12:13 | 9000 s | cut by its guard: 32 PASS / 0 FAIL each, identical, all 25 CMP gates PASS; the 4 checks after `BOUNDARY.nothing_outside_out_changed` (BOUNDARY negative control x2, LAND no-dir/no-write outside out) never ran. Not accepted (owner 12:37). |
| single rerun, 12:17 | 6000 s | stopped by the lead at 12:37 on the owner's order (4 checks printed). |
| **single (LD15c), 12:48-13:27** | 6000 s | **rc 0 both; 104/104 gates, 13/13 mutants; BASE 2314 s, NEW 2349 s; all 91 non-mutant checks PASS in both, names identical, incl. BOUNDARY, LAND and NC. Accepted.** |
| **compare (LD15c), 13:27-15:04** | 9000 s | **rc 0 both; 36/36 gates, 2/2 mutants; 5820 s; names identical. Accepted.** |

Outputs were moved out of the clones with sha256 lists before every reset: `logs/out_compare_{BASE,NEW}`,
`logs/out_single_cut0943_{BASE,NEW}`, `logs/out_single_ld3_{BASE,NEW}`, `logs/out_compare_ld3_{BASE,NEW}`.
After each part BASE git status was clean and NEW showed only the package files.

**Cause of the cut runs: leftover data/.** The BOUNDARY check scanned 1,157,519 (NEW) / 1,164,690 (BASE) files under `data/` on
12-15, against 34,713 on 12-14 (d1). `data/` held twelve 2026-12-14 test-output folders (`s109b_work` and `s109h_work` about 561K
files each). `git clean -fdxq` never removed them: a symlink loop under `data/out_land_single` (warning "Too many levels of symbolic
links"; `git clean -ndx` listed only `data/out_land_single/`). Owner 12:43: `data/` was emptied with `rm` (folder kept) in both
copies at 12:43-12:47 (1,126,118 files in BASE, 1,125,466 in NEW; lists `logs/data_removed_20261215_{BASE,NEW}.txt`), and the lane
reset and the ld scripts now empty `data/` with `rm` before `git clean` (`logs/lane.sh`, `logs/ld_*.sh`; old versions kept as
`*.pre_dataempty`; new runner `logs/ld3_20261215.sh` refuses to start a part unless `data/` is empty). Recorded in row B156.
d1's 34,713 files under `data/` were probably leftovers too (unconfirmed).

One more lead error: the first ld3 launch (12:47:38) lacked the venv line and found no `python`; nothing ran; relaunched 12:48:29.

## 4. Verdict
All suites accounted for under the owner's rules; land_defaults single and compare accepted. The d2 package is ready for the
owner's landing decision.
