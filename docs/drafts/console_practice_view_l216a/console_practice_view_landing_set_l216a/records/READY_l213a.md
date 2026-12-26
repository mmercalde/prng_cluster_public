# READY: the console shows what the model of each practice cycle leaned on, landing set

Base: c6ed5ce6d3f01c82d09567149e9184a0e82b9dd1, with `package_i26_land`, `package_join_land`, `package_i27_land` and `package_attribution_land` applied in that order. It lands behind the attribution report.
Proof and scratch folders: none left (`/tmp/l213a_*`, removed).

## Prior record

- **Searches** (this worktree, `c6ed5ce`): `grep -n -i attribution docs/TODO_CONSOLIDATED.md`; rows B111, B112, B118 there; `grep -rl 'git add -f' docs/drafts docs/*.md` and `git apply|git add` in the READYs of items 41 and 45 (the form of a hand landing); `m1_console_landing_set_s868a` (order, proof list, to-do edit). The searches over catalog, rulings, proposals, chapters, audits, backlog, leads and exchange are those of `records/READY_l207a.md` and `records/READ_l212a.md`; I did not repeat them.
- **Labels.** The need ("Make the completed records available to the existing Scientific Observation Console", owner, 2026-12-25, 6:20 PM): ALREADY RECORDED (`docs/exchange/from_beta/CHAT_BETA_MESSAGES_20261224.md:1165-1171`). The view, G1 to G4, N1 to N8: ALREADY RECORDED (`records/`). The corrections, their tests and this set: NEW. CHANGES A RULING: none.
- **Not searched:** the ruling files (`logs/`), the hosts, VM101, SER8, the private repository.

## What TFM can now do

On `/training`, for a practice run, a person chooses a draw and sees which model made its pool, every survivor's rank, seed and ten largest signed shares, all inputs in order, and hits against misses. Until now these records lay in the run's folders and nothing showed them. This is the open half of the owner's fifth condition.

I = `observation_console/ingest/import_practice.py`, J = `observation_console/static/app.js`, T = `tests/test_console_attribution_view.py`. The points of the view itself, with file and test: `records/READY_l207a.md` (its line numbers in I and J have moved by a few lines).

| Corrected (l212a's number) | Where | Test in T |
|---|---|---|
| **G1** One record with a value that is not a number is left out by name; the import goes on | I:498, `:504` | `test_a_value_that_is_not_a_number_leaves_out_this_record_only` |
| **G2** A cycle that stopped after a seal: "did not end with a sealed pool that was read back", with state and reason | I:464 | `test_a_cycle_that_stopped_after_a_seal_...` |
| **G3** The import says "OVER THE LIMIT" when the whole cache is; the runbook says how to make room | I:709; runbook `:39` | `test_an_import_over_the_limit_says_so_and_the_runbooks_way_makes_room` (does what the runbook says) |
| **G4** The last column's figure, and the sentence for a report being written | T only | `test_the_page_shows_a_chosen_draw`, `test_what_is_missing_is_named` |
| N1 No room: "not taken into the console", no longer "not recorded" | J:3982, I:609 | `test_no_room_and_no_workspace_...` |
| N2 A tiny share keeps its first digit and its sign | I:407 | `test_a_source_changed_after_its_import_and_a_tiny_share_are_told` |
| N3 "Same for all survivors" by LL-8's own count of different values, not by the input's name | I:440 | `test_a_finished_record_...`, `test_the_page_shows_a_chosen_draw` |
| N4 A sealed abstention is named as one | I:466 | with G2's test |
| N5 "the 10 largest of N inputs"; "some intervals leave out 0 by luck" | J:3904, `:3909`, I:400 | `test_the_page_shows_a_chosen_draw` (the first sentence; the second is words only) |
| N6 A run described without a workspace says so | J:3949, I:543 | with N1's test |
| N7 A source that changed after its import is one line at the next import | I:609 | with N2's test |

N8 (two cycles for one draw) is left as it is, by order.

**Planted faults:** l212a's four are now all caught (before: two). With G1, G2 or G3 undone, that gap's test fails too.

## What I ran, and what not

| File (one at a time, two threads) | Result |
|---|---|
| `tests/test_console_attribution_view.py` | 17 passed |
| `tests/test_console_o2_practice.py` | 17 passed |
| `tests/test_console_o2_view.py` | 65 passed, 2 skipped (no Chrome) |
| `tests/test_console_o2_serve.py` | 88 passed |
| `tests/test_console_o2_cache_swap.py` | 25 passed |
| `tests/test_observation_console_o1.py` | 51 passed, 6 skipped (no Chrome) |

Highest memory 0.49 GB. **Fixed paths:** none of the six names `/home/michael/distributed_prng_analysis`, `daily3` or a pointer file. The one ledger or seal name that is written, `pool_grades.jsonl` with its `ledger_line`, lies below `mkdtemp` (`tests/test_console_o2_practice.py:45`, `:88`).
**Not run:** the other files of `PROOF_LIST_attribution_view.md`, l212a's own programs (they need his made-up runs), a browser, the copy to SER8, items 45 and 47, any training, card or real Step 6. Nobody else has read the corrections yet.

## Limits

- Those of `records/READY_l207a.md`, apart from what is corrected above. Records of a real cycle have not been tried; l212a tried a neural net and one LightGBM model.
- About two runs of 300 cycles with 1,100 survivors fit into the 100 MB; the corrections did not change the size of the fixture's records.
- Making room is by hand: the whole run leaves the page, not only its attribution records.
- "OVER THE LIMIT" is a line, not a stop: the import still writes, as before.
- `docs/O2_OBSERVATION_CONTRACT_v1_20261208.md:128` does not name the new route; that file was not mine to change.

## What forbids "on", and which run turns it on

No switch. It shows something from the first practice run whose settings hold `loop_attribution: practice` (a run set up from a commit with the attribution landing), after the next import and copy (runbook, parts 1 and 2). On SER8 the page's server is started anew once. The run that is going on now has no such records and stays "not recorded".

## Landing, by hand

18 paths (`landing_paths.txt`). By hand, because of `tests/fixtures/practice_attribution_l207a.zip`: `.gitignore:99` ignores `*.zip`, and `scripts/owner_land.py` stages with a plain `git add`. The shape, one step at a time; the owner commits and pushes:

```
cd /home/michael/distributed_prng_analysis && git status --short && git log -1 --oneline
SET=docs/drafts/ch14_attribution_view_landing_set_l213a
git apply --check -v --whitespace=error-all $SET/package_attribution_view_land.diff
git apply $SET/package_attribution_view_land.diff
python3 -I $SET/todo_edit_attribution_view.py docs/TODO_CONSOLIDATED.md /tmp/todo_l213a.md --prev <landing before> --date <YYYY-MM-DD> --final
cp /tmp/todo_l213a.md docs/TODO_CONSOLIDATED.md
sha256sum -c --quiet $SET/landing_list.txt
grep -v '\.zip$' $SET/landing_paths.txt | xargs -d '\n' git add --
git add -f -- tests/fixtures/practice_attribution_l207a.zip
diff <(git diff --cached --name-only | LC_ALL=C sort) <(LC_ALL=C sort $SET/landing_paths.txt) && echo "18 paths, no other"
git commit -F $SET/commit_message.txt
git push origin main && git push public main
```

The set's folder is put in place first. No shift may show at the check, and the `diff` must print nothing but the last line. After the commit: `git ls-files tests/fixtures/practice_attribution_l207a.zip` must name the file.

**If l209a's package lands with this one:** put `delta_l213a.diff` on `package_l207a.diff` first, then his; the lists and sums here must then be made anew.

Nothing here measures hit rate. TFM is judged only by whether its pools hit more often than k/1000 on draws the sieve never saw.
