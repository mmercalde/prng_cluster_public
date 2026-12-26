# s857a: the request to Beta for the join, on item 26 as it lands now

**A switch set after the first draw still puts the new model live without a comparison.** l186a's correction does not reach this case. The rest is ready, except for two open marks that are yours to fill.

Base `7e81968` (checked first). Input sums: no fault. Both packages apply with no shifted line. Nothing was staged, committed or pushed.

## Prior record

**Searches:** the table at the top of the request (ten terms, with scope and counts), run again on `7e81968`. New since s856a: two files of Beta X-M1-ITEM16 R1, read only at their lines on the practice loop; they are about the card setting, not the join.

| Item | Label |
|---|---|
| Late switch: goes live on the floor of 75 | ALREADY RECORDED (s856a's report, fault 1) |
| It stays so on the new item 26, and why | NEW |
| Ruling changed by this job | none |

**Not searched:** `logs/` with the ruling files, the rest of `docs/drafts`, git history, the host, other machines, the private repository.

## The late switch

Both probes are on made-up draws (`probe_late_switch.out`).

| At the switch | Result |
|---|---|
| As the set-up leaves it: `models/reinforcement` is not there at all | "no live model to compare with"; the new model goes live on 75 alone and seals |
| A model file put there without its record (`probe_live_folder.py`, new) | refused, nothing trained, the old model seals |

The model in use stands in the loop's checkpoint, where item 26 does not look. **For the second practice run: set the switch before the first draw.** Limit 1 and question 6 say this.

## What changed

- **Request:** the item 26 lines (C) moved by four, except those above the correction; each was compared with its old text. T:613-640 is now T:612-637. New sums, `READY_l186a.md` and `delta_l186a.diff` as records, the owner's words of 1:44 PM word for word. Still seven questions.
- **Clone script:** the new sums and records. Dry tries as asked: item 26 not on the base OK, on it OK, both trees equal to the tested one; one changed file refused by name. Also refused: the old item 26, and a request with open marks.

## Tests, one process at a time, highest memory 592 MB

| File | Passed |
|---|---|
| `test_practice_loop_item54.py` (three parts: 25, 21, 19) | 65 |
| `test_b140_loop_staged_name.py` | 35 |
| `test_watcher_trigger_approval.py` | 248 |
| `test_retrain_histories.py` | 234 |

No red. Fixed paths: none of the four names the real tree; their pointer, ledger and seal files lie in pytest's folder. Two comments in `test_watcher_loop_lane_a.py`, which one of them imports, name old work folders. The tree was no repository, so an empty `.git` folder and a stand-in for `git ls-files` and `git rev-parse HEAD` stood in it.

**Not tried:** the real clone on VM101 (this job may not run `git clone`); real Steps 3, 5 and 6.

## Open

- `<LEAD: base, full sha>` and `<LEAD: attack ...>`. The script wants the attack with `--attack FILE` and its sha256 in the request.
- My inputs hold no attack on l186a's eight lines; the request says that only their builder has read them, as far as these records show.

Scratch folder `/var/tmp/s857a`: removed.

REQUEST JOIN ON THE NEW 26: bytes 20082; late switch: goes live; tests 4 of 4 files green; clone script tried 3 of 3 yes; faults found 1; open marks: base, attack on the join
