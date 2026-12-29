# X-M1-REGIME-RERUN R4: Alpha review request. CODE review before commit: a second interrupted rerun without its own list is refused; PUT_BACK only when every file is back by its sum; the right pin in the snapshot; synthetic practice only; off

## Prior record
**Searches by the lead** on main `00aef4d`, 2026-12-29: those of R1 to R3 stand; for this round your own R3 names the places.

| Where | What | Label |
|---|---|---|
| `docs/exchange/from_beta/X-M1-REGIME-RERUN_R3_BETA_REVIEW.md` | Q1 LIVE (a completed rerun hides the backups of a later interrupted one), Q3 and Q4 SUGGESTION (the scan of every journal), finding 2 (the pin's name), the separate damage probe | ALREADY RECORDED; all worked in but the probe, limit 1 |
| `docs/TODO_CONSOLIDATED.md` row B235 (`:649`) | the whole-swap recovery rule and the comparison conditions; you named it as missing from our R3 list | ALREADY RECORDED |
| The owner, 2026-12-29, 6:37 AM | "Yes, approve the additional correction round and subsequent Beta review. Correct the repeated-rerun recovery defect, preserve the existing recovery mechanism, and correct the configuration-file identity used by the verification test. Never report successful restoration when the required files have not been restored. Keep the correction bounded." | the order for this round |
| The owner, 2026-12-29, 7:10 AM, permanent, for Alpha and Beta | "An unreadable or inaccessible file must never automatically be interpreted as a nonexistent file. ... Diagnostic messages must accurately describe the actual recovered state." | the rule for point 2 |

Nothing CHANGES A RULING. **Not searched:** other hosts, the private repository, the owner's practice runs.

## Request
- **Review class: BEFORE COMMIT.** Base `82dd435`; your R3 stood on `9691f25`. Between them lie documents (at `6c60de4` the principle above in CLAUDE.md and AGENTS.md) and the Telegram text for a used-up retrain limit (`c4d7651`), which shares `tests/test_practice_loop_item54.py`. Since `5c42f74` (8:45 AM) main also holds the code of items 52 and 53 (your X-M1-SEAL-ON R3); it shares no file with this package, which applies on it without a change (tried); behind that main has exchange documents only. The tests below ran without that code.
- **Under review:** `package_regime_r4.diff`, sha256 `6a735e17cf7240e78e5d45338676a874032ac74a83b44257c33d78052190882a`. **New since R3: `_regime_close` and the words of `_record_refused` in `agents/watcher_loop.py`, 21 lines in, 8 out; three new tests (five cases), `files_of`, one list entry in `test_b140_loop_staged_name`.**
- **Review clone:** `/mnt/scratch/beta_copies/regime-r4b-20261229` (tree `03ba79ba568d3aab7e079eb086e097ed2a0c4c6c`); the package beside it, `.diff`; your R3 form, `/mnt/scratch/beta_copies/regime-r3b-20261228`; what is new alone, `/home/michael/tfm_inbox/vm/lead_20261224/s986_regime/delta_since_r3.diff`; logs, `/home/michael/tfm_inbox/vm/lead_20261224/s986_regime/logs_r4b/`.
- **Boundary:** main is for READING only (the owner's permanent rule, 2026-12-28, 7:56 PM): no program, test or probe is imported or run from main's folder or with main on the program path. For a comparison take the base commit in a scratch copy. Write nothing but your review file. Start every test with `env -u TFM_WATCHER_HALT_PATH -u TFM_WATCHER_HALT_LEGACY`. Made-up draws in a temporary folder; no card, no rig, no real step, no training.
- **Who did what, all Claude:** the lead wrote it; s986a read it without having written it: BREAK 0, GAP 2, NIT 1, all taken in, `/home/michael/tfm_inbox/kr/s986a/docs/drafts/m1_regime_r4_read_s986a/ATTACK_s986a.md`. One gap was a wrong test of the lead's, corrected; the other, that the refusal did not say what to do, is closed in the lead's own shorter words (point 2), read by nobody else.

## What changed since R3
1. **Your Q1, Q3 and Q4.** Has the interrupted swap its own COPIES line, it is used and no other journal is read. Has it none, the earlier journals are read only if old files lie beside the live ones, and an earlier swap owns such a file only from its COPIES line until its REMOVED. Whatever is left without an owner is refused before anything is put back, as in R3.
2. **The owner's sentence as the rule:** behind the put-back every file is summed against the journal's old sum; `PUT_BACK` is written only when all are right. Otherwise it is refused by name, with "there was none before, remove it" or the old sha256; a file that somebody else wrote is still left alone. The common refusal said "nothing was written" there too, though the other files had been put back (s986a, NIT 1); on this road it now says "every other file of the rerun is the old one again" (one parameter; the lead's, read by nobody else).
3. **Your finding 2:** `files_of` takes the pin's name from `pin_path_for`.
4. **Tests:** your sequence of a second rerun, with its journal gone and with its COPIES line torn (refused twice, nothing moved, no PUT_BACK, no seal; with the journal back every file back and one seal); an earlier journal that stays unreadable while the own list is there (not read, all goes on); a live file written by hand after the kill, one that was there before and one that was not. The item 26 leftover case stands.

## Questions
- **Q1.** Is there an order of events in which an earlier journal still owns a file that is not its own, or a real leftover has no owner?
- **Q2.** Can `PUT_BACK` still be written over a workspace that is not the old one?
- **Q3.** Is an honest practice now refused on a road where R3 went on?
- **Q4, the owner's question.** Does this correction bring in a temporary limitation, a duplicate function or an unnecessary performance restriction?

## Limits
1. **Your separate damage probe:** a decision edited by hand so that only `regime_search` is missing still ends `STOPPED interrupted` with the new files live. No program of ours writes such a decision.
2. The limits 1 to 4 and 6 to 8 of R3 hold; limit 5 of R3 is closed by point 1.

## Tests on exactly this package (the Kamrui, processor only, made-up data, stand-in steps)
| File | Result |
|---|---|
| `test_b140_loop_staged_name` | 38 passed |
| `test_b161_sealed_write_back` | 60 passed |
| `test_loop_real_cycle` | 168 passed |
| `test_loop_real_mode` | 83 passed |
| `test_practice_loop_aligned_s911a` | 15 passed |
| `test_practice_loop_item54` | 131 passed |
| `test_s965a_regime_leftovers` | 12 passed |

Red before, on your R3 form: the second rerun without its list (both cases) and the unreadable earlier journal. Three planted faults of s986a, each caught.

## Logs, sha256
- `test_b140_loop_staged_name.log` `423dd2c532bf40dd0fffa4a968679ac7c4d1ab7f23d80303210ebdca8cf8c4b6`
- `test_b161_sealed_write_back.log` `363939bf61e455f7f26297da10acf5a9565b7d757e4328f413661dc91af97550`
- `test_loop_real_cycle.log` `b5397266346937ec373743d4dd210d5a46c741a18eb439a36e6da1742d6c4c67`
- `test_loop_real_mode.log` `b8369754da6ae46c7d98d6a9e19919b2da3a61b552a71fcb96df881cb04718df`
- `test_practice_loop_aligned_s911a.log` `3807f193235e6528990d19e0cf48a9fa70321c568c87580437abcbdbca8d6fd9`
- `test_practice_loop_item54.log` `627626cf94494d22ccdd0621f18f20efdb74088ce90077639069b35e71643f94`
- `test_s965a_regime_leftovers.log` `d84fe5bf6b357934415978ccf48b9f8a0accf2e8b982cd4ffc86df075ead707c`

This package measures no hit rate.
